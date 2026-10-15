"""Virality scoring for 15-60s segments.

Every sentence-aligned segment in the video is scored on four measurable signals:
  hook      - how strong the first 3 seconds are (question, bold claim, direct address, loud open...)
  emotion   - text sentiment intensity (VADER + hype words) and vocal arousal (loudness vs. the rest of the video)
  keywords  - density of scroll-stopping trigger words + the video's own key topic terms
  pacing    - lack of dead air (silent gaps with low audio) and speech rate
plus an ending check (story). The LLM later refines hook/emotion/story for the shortlist.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .audio import HOP

WEIGHTS = {"hook": 0.30, "emotion": 0.25, "keywords": 0.15, "pacing": 0.15, "story": 0.15}

QUESTION_STARTS = {"what", "why", "how", "who", "when", "where", "which", "did", "do", "does", "is", "are", "can",
                   "could", "would", "should", "will", "have", "has", "ever", "whats", "what's"}
CONJ_STARTS = {"and", "but", "so", "because", "cause", "um", "uh", "like", "or", "which", "then", "also", "anyway",
               "plus", "though", "although", "whereas", "mm", "hmm", "yeah", "okay", "ok", "right"}
DANGLING_STARTS = {"it", "that", "he", "she", "they", "them", "him", "her", "those", "these", "there", "its", "it's"}
TRIGGERS = {
    # curiosity / bold claims
    "never", "always", "best", "worst", "most", "least", "secret", "secrets", "truth", "nobody", "everyone",
    "everybody", "actually", "only", "biggest", "craziest", "insane", "crazy", "wild", "unbelievable", "shocking",
    "mistake", "mistakes", "wrong", "stop", "finally", "exposed", "hidden", "impossible", "ridiculous",
    "absolutely", "terrible", "amazing", "incredible", "perfect", "dangerous", "illegal", "banned", "fired", "quit",
    "broke", "rich", "millionaire", "money", "free", "warning", "problem", "fail", "failed", "lie", "lied", "lying",
    "scam", "scammed", "hate", "afraid", "scared", "die", "died", "dead", "kill", "killed", "war", "fight", "crying",
    "cried", "proof", "imagine", "seriously", "omg", "goated", "clutch", "huge", "massive", "legendary", "unreal",
    "dumbest", "stupid", "genius", "hilarious", "jail", "sue", "police", "cops", "record", "won", "lost",
}  # everyday filler ("bro", "real", "how", profanity) is left out: streamers say it constantly
HYPE = {"bro", "bruh", "dude", "yo", "omg", "holy", "wtf", "goated", "clutch", "dang", "damn", "hell", "shit",
        "fuck", "fucking", "insane", "crazy", "wild", "unreal", "unbelievable", "legendary", "hilarious", "screaming"}
TRIGGER_PHRASES = [
    "oh my god", "no way", "what the", "let's go", "lets go", "you won't believe", "here's why", "the truth",
    "nobody talks about", "i can't believe", "are you serious", "what if", "the reason", "the secret",
    "pay attention", "listen to this", "watch this", "here's the thing", "the problem is", "you need to",
    "don't do", "i was wrong", "the craziest", "the worst", "the best", "never again", "shut up", "are you kidding",
    "you have to", "this is why", "the real reason", "nobody knows", "i'm done", "oh no",
]
# brand safety: slurs and explicit sexual terms get clips limited or demonetized (profanity alone usually doesn't)
UNSAFE_PATTERNS = [(re.compile(p), w) for p, w in [
    (r"^nigg", 25), (r"^fag", 25), (r"^retard", 20), (r"^tranny", 25), (r"^chink", 25), (r"^spic$", 25),
    (r"^puss(y|ies)$", 12), (r"^dick", 10), (r"^cock", 12), (r"^cum", 12), (r"^porn", 15), (r"^whore", 15),
    (r"^slut", 15), (r"^rape", 25),
]]
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twenty", "fifty", "hundred",
                "thousand", "million", "billion", "percent", "dollars"}
STOP = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have having he her here hers
herself him himself his i if in into is it its itself just me more my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were what when where which while who whom why
will with you your yours yourself yourselves gonna wanna yeah like know really think going right well okay thing
things something actually kind sort mean said says want look little lot much even still back could would also get got
make made people time come came went goes say""".split())

_vader = None


def _sia():
    global _vader
    if _vader is None:
        _vader = SentimentIntensityAnalyzer()
    return _vader


def norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower()).strip("'")


def build_sentences(segments: list) -> list[dict]:
    """Split Whisper words into sentences (punctuation or a long pause ends one)."""
    words = [w for s in segments for w in s["words"] if w["word"].strip()]
    sents, cur = [], []

    def flush():
        if cur:
            sents.append({"start": cur[0]["start"], "end": cur[-1]["end"], "words": list(cur),
                          "text": "".join(w["word"] for w in cur).strip()})
            cur.clear()

    for w in words:
        if cur and w["start"] - cur[-1]["end"] > 0.9:
            flush()
        cur.append(w)
        if re.search(r"[.?!][\"')]?$", w["word"].strip()) or len(cur) >= 45:
            flush()
    flush()
    k = 0
    for s in sents:
        s["w0"], s["w1"] = k, k + len(s["words"]) - 1
        k += len(s["words"])
    return sents


@dataclass
class Candidate:
    i: int
    j: int
    start: float
    end: float
    scores: dict = field(default_factory=dict)  # hook/emotion/keywords/pacing/story/replay, 0-100
    details: dict = field(default_factory=dict)
    base: float = 0.0
    llm: dict | None = None

    @property
    def dur(self):
        return self.end - self.start


class Scorer:
    def __init__(self, segments: list, loudness: np.ndarray, title: str = "", heatmap: list | None = None,
                 brand_safe: bool = True):
        self.brand_safe = brand_safe
        self.sents = build_sentences(segments)
        self.words = [w for s in self.sents for w in s["words"]]
        self.tokens = [norm(w["word"]) for w in self.words]
        n = len(self.words)
        self.ws = np.array([w["start"] for w in self.words])
        self.we = np.array([w["end"] for w in self.words])

        self.loud_pct = self._loudness_rank(np.asarray(loudness, float))
        self.loud_prefix = np.concatenate([[0], np.cumsum(self.loud_pct)])

        # per-word trigger / hype / key-term flags
        trig = np.array([t in TRIGGERS for t in self.tokens], float)
        self.hype = np.array([t in HYPE for t in self.tokens], float)
        self.phrase_at = np.zeros(n)
        joined = [" ".join(self.tokens[k:k + 5]) for k in range(n)]
        for k, text in enumerate(joined):
            if any(text.startswith(p) for p in TRIGGER_PHRASES):
                self.phrase_at[k] = 1
        trig += self.phrase_at
        self.trig = trig
        unsafe = np.zeros(n)
        for k, t in enumerate(self.tokens):
            for pat, w in UNSAFE_PATTERNS:
                if pat.search(t):
                    unsafe[k] = w
                    break
        self.P_unsafe = np.concatenate([[0], np.cumsum(unsafe)])
        content = np.array([len(t) > 3 and t not in STOP and not t.isdigit() for t in self.tokens], float)
        self.key_terms = self._key_terms(title)
        key = np.array([c and t in self.key_terms for t, c in zip(self.tokens, content)], float)
        self.P_trig, self.P_hype, self.P_key, self.P_content = (np.concatenate([[0], np.cumsum(a)]) for a in
                                                                (trig, self.hype, key, content))

        # dead air: a gap between words that is long AND quiet (loud gaps = gameplay/action, not dead)
        gaps = np.maximum(self.ws[1:] - self.we[:-1], 0) if n > 1 else np.zeros(0)
        dead = np.zeros_like(gaps)
        for k, g in enumerate(gaps):
            if g > 0.6 and self.loud_mean(self.we[k], self.ws[k + 1]) < 0.45:
                dead[k] = g - 0.3  # a breath is fine; the rest is dead
        self.dead = dead
        self.P_dead = np.concatenate([[0], np.cumsum(dead)])
        self.P_ndead = np.concatenate([[0], np.cumsum(dead > 0.5)])

        sia = _sia()
        self.sent_emo = np.array([abs(sia.polarity_scores(s["text"])["compound"]) for s in self.sents])
        self.sent_dur = np.array([max(s["end"] - s["start"], 0.3) for s in self.sents])
        self.hooks = [self._hook(i) for i in range(len(self.sents))]

        # replay heatmap on a 1-second grid
        self.replay_grid = None
        if heatmap:
            dur = int(math.ceil(max(b["end_time"] for b in heatmap))) + 1
            grid = np.zeros(dur)
            for b in heatmap:
                grid[int(b["start_time"]):int(math.ceil(b["end_time"]))] = b["value"]
            self.replay_grid = grid

    # ---------- helpers ----------

    @staticmethod
    def _loudness_rank(db: np.ndarray, block: int = 300, reach: int = 10) -> np.ndarray:
        """0-1 vocal energy: half global percentile, half relative to the surrounding ~10 minutes.
        Long streams swing between quiet chatting and loud games; a shout should stand out from its own section."""
        n = len(db)
        if not n:
            return db
        glob = np.empty(n)
        glob[np.argsort(db, kind="stable")] = np.linspace(0, 1, n)
        local = np.empty(n)
        nb = (n + block - 1) // block
        for b in range(nb):
            win = db[max(0, (b - reach) * block):min(n, (b + reach + 1) * block)]
            q1, med, q3 = np.percentile(win, [25, 50, 75])
            spread = max((q3 - q1) / 1.35, 1.5)
            seg = slice(b * block, min(n, (b + 1) * block))
            local[seg] = 1 / (1 + np.exp(-(db[seg] - med) / spread * 1.2))
        return 0.5 * glob + 0.5 * local

    def loud_mean(self, t0, t1) -> float:
        a, b = int(t0 / HOP), max(int(t1 / HOP), int(t0 / HOP) + 1)
        b = min(b, len(self.loud_pct))
        if a >= b:
            return 0.5
        return (self.loud_prefix[b] - self.loud_prefix[a]) / (b - a)

    def replay(self, t0, t1) -> float | None:
        """Mostly the clip's peak: containing the rewatched moment matters more than the average around it."""
        if self.replay_grid is None:
            return None
        seg = self.replay_grid[int(t0):max(int(t1), int(t0) + 1)]
        if not len(seg):
            return 0.0
        return float(0.4 * seg.mean() + 0.6 * seg.max())

    def replay_peaks(self, top: int = 5, min_value: float = 0.5) -> list[float]:
        """Times of the strongest local maxima of the replay graph, at least 20s apart."""
        if self.replay_grid is None:
            return []
        g = self.replay_grid
        peaks = []
        for t in np.argsort(-g):
            if g[t] < min_value or len(peaks) >= top:
                break
            if all(abs(t - p) >= 20 for p in peaks):
                peaks.append(int(t))
        return peaks

    def _key_terms(self, title: str, top: int = 40) -> set:
        df, tf = Counter(), Counter()
        for s in self.sents:
            toks = {norm(w["word"]) for w in s["words"]}
            toks = {t for t in toks if len(t) > 3 and t not in STOP and not t.isdigit()}
            df.update(toks)
        for t in self.tokens:
            if len(t) > 3 and t not in STOP and not t.isdigit():
                tf[t] += 1
        n = max(len(self.sents), 1)
        ranked = sorted(tf, key=lambda t: -(tf[t] * math.log(1 + n / df[t])) if tf[t] >= 2 else 0)
        terms = set(ranked[:top])
        terms |= {norm(t) for t in title.split() if len(norm(t)) > 3 and norm(t) not in STOP}
        return terms

    def _hook(self, i: int) -> tuple[float, list]:
        s = self.sents[i]
        t0 = s["start"]
        k0 = s["w0"]
        k1 = k0
        while k1 + 1 < len(self.words) and self.words[k1 + 1]["start"] < t0 + 3.0:
            k1 += 1
        toks = self.tokens[k0:k1 + 1]
        first = toks[0] if toks else ""
        text3 = " ".join(toks)
        score, tags = 40.0, []
        first_q = s["text"].rstrip().endswith("?") or text3.startswith("what if")
        if first_q:
            # "Am I right?" / "Wasn't she?" are tag questions, not hooks
            n_q = len(s["words"])
            if n_q >= 5 and not (n_q <= 7 and DANGLING_STARTS & set(self.tokens[k0:k0 + n_q])):
                score += 25
                tags.append("question")
            elif n_q >= 3:
                score += 6
        bold = [t for t in toks if t in TRIGGERS and t not in HYPE] or self.phrase_at[k0:k1 + 1].any()
        if bold:
            score += 18
            tags.append("bold claim")
        if any(t in ("you", "your", "you're", "youre", "yourself") for t in toks):
            score += 12
            tags.append("direct address")
        if any(t.isdigit() or t in NUMBER_WORDS for t in toks):
            score += 8
            tags.append("number")
        if self.sent_emo[i] > 0.5:
            score += 12
            tags.append("emotional")
        if self.hype[k0:k1 + 1].any():
            score += 8
            tags.append("hype reaction")
        if self.loud_mean(t0, t0 + 3) > 0.7:
            score += 8
            tags.append("loud open")
        if first in CONJ_STARTS:
            score -= 25
            tags.append("-starts mid-thought")
        elif first in DANGLING_STARTS and not bold:
            score -= 10
            tags.append("-needs context")
        if len(toks) < 5:
            score -= 10
            tags.append("-slow open")
        return float(np.clip(score, 0, 100)), tags

    # ---------- candidates ----------

    def candidates(self, min_len: float, max_len: float) -> list[Candidate]:
        out = []
        S = self.sents
        for i in range(len(S)):
            for j in range(i, len(S)):
                dur = S[j]["end"] - S[i]["start"]
                if dur > max_len:
                    break
                if dur >= min_len:
                    out.append(self.score(i, j))
        self._calibrate(out)
        return out

    @staticmethod
    def _calibrate(cands: list) -> None:
        """Blend absolute scores with rank inside this video. A streamer who is always loud and always swearing
        would otherwise max out emotion/keywords on every clip, leaving nothing to tell the clips apart."""
        if len(cands) < 20:
            return
        for key in ("hook", "emotion", "keywords"):
            vals = np.array([c.scores[key] for c in cands])
            ranks = np.empty(len(vals))
            ranks[np.argsort(vals, kind="stable")] = np.linspace(0, 100, len(vals))
            for c, r in zip(cands, ranks):
                c.scores[key] = 0.5 * c.scores[key] + 0.5 * r
        for c in cands:
            c.base = virality(c.scores)

    def score(self, i: int, j: int) -> Candidate:
        S = self.sents
        start, end = S[i]["start"], S[j]["end"]
        dur = max(end - start, 1.0)
        w0, w1 = S[i]["w0"], S[j]["w1"]
        nwords = w1 - w0 + 1

        hook, hook_tags = self.hooks[i]

        # emotion: text intensity (duration-weighted mean + peak) and vocal arousal
        emo = self.sent_emo[i:j + 1]
        wts = self.sent_dur[i:j + 1]
        text_int = 0.6 * float(np.average(emo, weights=wts)) + 0.4 * float(emo.max())
        hype_n = self.P_hype[w1 + 1] - self.P_hype[w0]
        text_score = min(100.0, text_int / 0.65 * 100 + min(15.0, hype_n * 4))
        a, b = int(start / HOP), min(int(end / HOP), len(self.loud_pct))
        seg = self.loud_pct[a:b] if b > a else np.array([0.5])
        audio_score = 100 * (0.5 * float(seg.mean()) + 0.5 * float(np.percentile(seg, 90)))
        emotion = 0.5 * text_score + 0.5 * audio_score

        # keywords: trigger density + on-topic key terms
        trig_n = self.P_trig[w1 + 1] - self.P_trig[w0]
        content_n = max(self.P_content[w1 + 1] - self.P_content[w0], 1)
        key_n = self.P_key[w1 + 1] - self.P_key[w0]
        per100 = trig_n * 100 / max(nwords, 1)
        keywords = 0.6 * min(100.0, per100 * 15) + 0.4 * min(100.0, key_n / content_n * 400)

        # pacing: dead air and speech rate
        dead_s = float(self.P_dead[w1] - self.P_dead[w0])
        n_pauses = int(self.P_ndead[w1] - self.P_ndead[w0])
        max_gap = float(self.dead[w0:w1].max()) if w1 > w0 else 0.0
        wps = nwords / dur
        pacing = 100 - min(70.0, dead_s / dur * 250) - max(0.0, max_gap - 1.2) * 12 - max(0.0, 2.0 - wps) * 35
        pacing = float(np.clip(pacing, 0, 100))

        # story (pre-LLM): does it land on a finished sentence followed by a natural beat?
        last = S[j]
        story = 45.0
        if re.search(r"[.?!][\"')]?$", last["text"]):
            story += 25
        if j + 1 < len(S) and S[j + 1]["start"] - last["end"] > 0.5:
            story += 15
        if self.sent_emo[j] > 0.5:
            story += 10
        if hook_tags and "-starts mid-thought" in hook_tags:
            story -= 10

        scores = {"hook": hook, "emotion": emotion, "keywords": keywords, "pacing": pacing, "story": story}
        if self.brand_safe:
            scores["safety"] = max(0.0, 100 - float(self.P_unsafe[w1 + 1] - self.P_unsafe[w0]))
        replay = self.replay(start, end)
        if replay is not None:
            scores["replay"] = 100 * replay
        trig_words = [self.tokens[k] for k in range(w0, w1 + 1) if self.trig[k] and self.tokens[k] in TRIGGERS]
        details = {
            "hook_tags": hook_tags, "text_emotion": text_score, "vocal_energy": audio_score,
            "trigger_words": [w for w, _ in Counter(trig_words).most_common(4)],
            "dead_air": dead_s, "pauses": n_pauses, "wps": wps, "hook_text": " ".join(
                w["word"].strip() for w in self.words[w0:w1 + 1] if w["start"] < start + 3.0),
        }
        c = Candidate(i, j, start, end, scores, details)
        c.base = virality(scores)
        return c

    def text(self, c: Candidate) -> str:
        return " ".join(s["text"] for s in self.sents[c.i:c.j + 1])


def virality(scores: dict) -> float:
    v = sum(WEIGHTS[k] * scores[k] for k in WEIGHTS)
    if "replay" in scores:  # real viewer behaviour is the strongest single signal we have
        v = 0.75 * v + 0.25 * scores["replay"]
    if "safety" in scores:  # platforms limit reach on slurs / explicit content
        v *= 0.7 + 0.3 * scores["safety"] / 100
    return v


def apply_llm(c: Candidate, llm: dict) -> None:
    """Blend the LLM's 0-10 judgments into the measured signals."""
    def r(key):
        try:
            return float(np.clip(float(llm.get(key, 5)), 0, 10)) * 10
        except (TypeError, ValueError):
            return 50.0

    c.llm = llm
    c.scores["hook"] = 0.5 * c.scores["hook"] + 0.5 * r("hook")
    c.scores["emotion"] = 0.7 * c.scores["emotion"] + 0.3 * r("emotion")
    c.scores["story"] = 0.5 * r("payoff") + 0.5 * r("standalone")
    if "safety" in c.scores and "brand_safe" in llm:
        c.scores["safety"] = min(c.scores["safety"], 0.5 * c.scores["safety"] + 0.5 * r("brand_safe"))


def explain(c: Candidate) -> str:
    """'Score: 88/100 - Strong question hook, high sentiment, no pauses'"""
    s, d = c.scores, c.details
    good, bad = [], []

    hook_kinds = [t for t in d["hook_tags"] if not t.startswith("-")]
    hook_flaws = [t[1:] for t in d["hook_tags"] if t.startswith("-")]
    kind = " + ".join(hook_kinds[:2])
    if s["hook"] >= 75:
        good.append((s["hook"], f"strong {kind} hook" if kind else "strong hook"))
    elif s["hook"] >= 55:
        good.append((s["hook"] - 20, f"decent {kind} hook" if kind else "decent hook"))
    else:
        bad.append(f"weak hook ({hook_flaws[0]})" if hook_flaws else "weak hook")

    if s["emotion"] >= 70:
        extra = " and loud reaction" if d["vocal_energy"] >= 75 else ""
        good.append((s["emotion"], f"high emotional intensity{extra}"))
    elif s["emotion"] >= 50:
        good.append((s["emotion"] - 25, "moderate emotion"))
    else:
        bad.append("flat delivery")

    if s["keywords"] >= 60 and d["trigger_words"]:
        good.append((s["keywords"] - 10, "trigger words (" + ", ".join(d["trigger_words"][:3]) + ")"))
    elif s["keywords"] < 30:
        bad.append("few hook words")

    if s["pacing"] >= 88:
        good.append((s["pacing"] - 15, "no dead air" + (f", fast {d['wps']:.1f} words/s" if d["wps"] >= 3.3 else "")))
    elif s["pacing"] >= 65:
        good.append((s["pacing"] - 30, "tight pacing"))
    else:
        bad.append(f"{d['pauses']} pause{'s' if d['pauses'] != 1 else ''} ({d['dead_air']:.1f}s dead air)"
                   if d["pauses"] else f"slow speech ({d['wps']:.1f} words/s)")

    if s["story"] >= 72:
        good.append((s["story"], "ends on a payoff"))
    elif s["story"] < 50:
        bad.append("weak ending")

    if s.get("safety", 100) < 70:
        bad.insert(0, "risky content (slurs/explicit) may get limited")
    if s.get("replay", 0) >= 60:
        good.append((s["replay"] + 10, "viewers rewatched this part"))

    good.sort(key=lambda g: -g[0])
    parts = [g[1] for g in good[:4]]
    text = ", ".join(parts) if parts else "average across the board"
    if bad:
        text += ("; but " if parts else "; ") + ", ".join(bad[:2])
    return f"Score: {round(virality(s))}/100 – {text[0].upper()}{text[1:]}"
