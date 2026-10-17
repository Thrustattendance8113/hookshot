import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np
import requests

from .scoring import Candidate, Scorer, apply_llm, explain, virality

OLLAMA = "http://localhost:11434"


@dataclass
class Clip:
    start: float
    end: float
    title: str
    hook: str = ""  # on-screen hook text for the first seconds
    thumb_text: str = ""  # 2-4 words for the thumbnail
    reason: str = ""  # the LLM's one-line take
    reasoning: str = ""  # "Score: 88/100 - Strong question hook, ..."
    hashtags: list = field(default_factory=list)
    virality: int = 0
    breakdown: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    @property
    def score(self) -> float:
        return self.virality / 100

    def to_dict(self):
        return asdict(self)


# ---------- local LLM (Ollama) ----------

def ensure_ollama_model(model: str, log=print) -> bool:
    try:
        tags = requests.get(f"{OLLAMA}/api/tags", timeout=5).json()
    except requests.RequestException:
        log("Ollama is not running - start the Ollama app for AI judging. Scoring with measured signals only.")
        return False
    names = {m["name"] for m in tags.get("models", [])}
    if model in names or f"{model}:latest" in names:
        return True
    log(f"Pulling Ollama model {model} (one-time download)...")
    r = requests.post(f"{OLLAMA}/api/pull", json={"model": model, "stream": False}, timeout=3600)
    return r.ok


RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {
        "hook": {"type": "integer"},
        "emotion": {"type": "integer"},
        "payoff": {"type": "integer"},
        "standalone": {"type": "integer"},
        "brand_safe": {"type": "integer"},
        "title": {"type": "string"},
        "hook_text": {"type": "string"},
        "thumbnail_text": {"type": "string"},
        "reason": {"type": "string"},
        "hashtags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["hook", "emotion", "payoff", "standalone", "brand_safe", "title", "hook_text", "thumbnail_text", "reason", "hashtags"],
}

SYSTEM = ("You are a ruthless short-form video editor who has reviewed thousands of TikToks, YouTube Shorts and Reels. "
          "You judge whether a clip will stop a scroller and hold them to the end. Most clips are mediocre; "
          "you only give high scores to clips that genuinely earn them.")


def _rubric_prompt(title: str, uploader: str, hook_text: str, text: str, dur: float) -> str:
    # the video title is deliberately left out: small models just paraphrase it instead of naming the moment
    return f"""Creator: {uploader or 'unknown'}

Candidate clip ({dur:.0f}s).
FIRST 3 SECONDS (the hook): "{hook_text}"
FULL CLIP TRANSCRIPT: "{text}"

Score each 0-10 (5 = average clip, 8+ = top 10%, 10 = exceptional):
- hook: would the first 3 seconds stop someone scrolling? Questions, bold or controversial claims, conflict, surprise and strong emotion score high. Starting mid-sentence, with filler, or with words that need earlier context ("and so that's why", "he said") scores low.
- emotion: emotional intensity - humor, anger, shock, excitement, awe, vulnerability, hype.
- payoff: does it end on a punchline, reveal, strong conclusion or reaction? Cut off mid-thought = low.
- standalone: does it make complete sense to someone who never saw the video?
- brand_safe: how safe it is for TikTok/YouTube distribution and ads. Slurs, hate, sexual content or harassment = 0-3; heavy swearing alone = 5-7; clean = 9-10.
Sponsor reads, intros, outros, housekeeping and filler get 0-2 on everything.

Also write:
- title: catchy, curiosity-driven, max 60 characters, no quotes or emojis. It must describe what happens in THIS clip specifically. Keep it platform-safe: no slurs or explicit words, even if the clip has them
- hook_text: on-screen text for the opening, max 8 words, makes people want to keep watching
- thumbnail_text: 2-4 punchy words for the thumbnail that create curiosity (e.g. "THEY DID WHAT", "WORST MISTAKE EVER"); platform-safe
In the title, hook_text and thumbnail_text, never guess anyone's gender: use the creator's name, "they", or no pronoun.
- reason: one short sentence on why it will or won't perform
- hashtags: 3-5 relevant hashtags"""


def ask_rubric(model: str, prompt: str) -> dict | None:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "format": RUBRIC_SCHEMA,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
    }
    for _ in range(2):
        try:
            r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=300)
            r.raise_for_status()
            return json.loads(r.json()["message"]["content"])
        except (requests.RequestException, json.JSONDecodeError, KeyError):
            continue
    return None


# ---------- selection ----------

def shortlist(cands: list[Candidate], k: int, max_overlap: float = 0.25, min_gap: float = 0.0) -> list[Candidate]:
    """Best-first, dropping anything that overlaps (or sits within min_gap seconds of) an already chosen segment."""
    picked = []
    for c in sorted(cands, key=lambda c: -c.base):
        if all(min(c.end, p.end) - max(c.start, p.start) < max_overlap * min(c.dur, p.dur)
               and (min_gap <= 0 or c.start >= p.end + min_gap or c.end <= p.start - min_gap) for p in picked):
            picked.append(c)
            if len(picked) >= k:
                break
    return picked


def to_clip(c: Candidate, scorer: Scorer) -> Clip:
    llm = c.llm or {}
    text = scorer.text(c)
    title = str(llm.get("title", "")).strip().strip('"')[:80] or " ".join(text.split()[:9])
    return Clip(
        start=max(0.0, c.start - 0.1), end=c.end + 0.35, title=title,
        hook=str(llm.get("hook_text", "")).strip().strip('"')[:60],
        thumb_text=str(llm.get("thumbnail_text", "")).strip().strip('"')[:40],
        reason=str(llm.get("reason", "")).strip(),
        reasoning=explain(c),
        hashtags=[("#" + str(h).lstrip("#").replace(" ", "")) for h in llm.get("hashtags", [])][:5],
        virality=int(round(virality(c.scores))),
        breakdown={k: int(round(v)) for k, v in c.scores.items()},
        details={**{k: v for k, v in c.details.items() if k != "hook_tags"},
                 "hook_tags": c.details["hook_tags"], "text": text},
    )


def find_clips(segments: list, loudness: np.ndarray, heatmap: list, duration: float, title: str, uploader: str,
               num_clips: int = 5, min_len: float = 15, max_len: float = 60, model: str = "qwen3:8b",
               brand_safe: bool = True, log=print) -> tuple[list[Clip], list[Clip]]:
    """Returns (picked clips, runners-up), both sorted by Virality Score."""
    scorer = Scorer(segments, loudness, title, heatmap, brand_safe)
    long_video = duration > 40 * 60
    # long streams: one clip per moment (several framings of the same incident are near-duplicates)
    final_gap, judge_gap = (120.0, 30.0) if long_video else (10.0, 0.0)
    cands = scorer.candidates(min_len, max_len)
    if not cands:
        raise RuntimeError("No speech segments of the requested length were found.")
    log(f"Scored {len(cands):,} possible segments on hook, emotion, keywords and pacing")

    # judge more candidates on long videos, roughly one per 4 minutes, within an LLM time budget
    k = int(min(72, max(4 * num_clips, 16, duration / 240)))
    short = shortlist(cands, k=k, min_gap=judge_gap)
    # make sure the moments viewers rewatched most always reach the judge
    for t in scorer.replay_peaks():
        if not any(c.start <= t <= c.end for c in short):
            around = [c for c in cands if c.start <= t <= c.end]
            if around:
                short.append(max(around, key=lambda c: c.base))
    if ensure_ollama_model(model, log):
        log(f"AI judging the top {len(short)} segments...")
        done = [0]

        def judge(c: Candidate):
            res = ask_rubric(model, _rubric_prompt(title, uploader, c.details["hook_text"], scorer.text(c), c.dur))
            done[0] += 1
            if done[0] % 5 == 0 or done[0] == len(short):
                log(f"  judged {done[0]}/{len(short)}")
            return c, res

        with ThreadPoolExecutor(max_workers=3) as pool:
            for c, res in pool.map(judge, short):
                if res:
                    apply_llm(c, res)

    for c in short:
        c.base = virality(c.scores)
    ranked = shortlist(short, k=len(short), min_gap=final_gap)  # final order by Virality Score, spaced out
    clips = [to_clip(c, scorer) for c in ranked]
    picked, runners = clips[:num_clips], clips[num_clips:num_clips + 10]
    log(f"Top Virality Scores: {', '.join(str(c.virality) for c in picked)}")
    return picked, runners
