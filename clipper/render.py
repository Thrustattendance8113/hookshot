import os
import re
import statistics
import subprocess
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np
import requests

from .picker import Clip
from .utils import FFMPEG, MODELS_DIR, video_encoder_args

OUT_W, OUT_H = 1080, 1920
STACK_TOP_H = 768  # facecam panel height in "stack" layout; gameplay fills the rest
YUNET = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
SAMPLE_FPS = 4


# ---------- face analysis ----------

def detect_faces(src: Path, info: dict, start: float, dur: float) -> list[list[tuple]]:
    """Faces per sample (SAMPLE_FPS) as normalized (cx, cy, w, h, score)."""
    W, H = info["width"], info["height"]
    sw = 640
    sh = int(round(sw * H / W / 2) * 2)
    if not YUNET.exists():  # small (230 KB) Apache-2.0 model from OpenCV Zoo, fetched on first use
        YUNET.parent.mkdir(parents=True, exist_ok=True)
        YUNET.write_bytes(requests.get(YUNET_URL, timeout=60).content)
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (sw, sh), 0.6, 0.3, 20)
    proc = subprocess.Popen(
        [FFMPEG, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
         "-vf", f"fps={SAMPLE_FPS},scale={sw}:{sh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    samples, size = [], sw * sh * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
        _, faces = det.detect(frame)
        found = []
        if faces is not None:
            for f in faces:
                x, y, w, h = f[:4]
                found.append(((x + w / 2) / sw, (y + h / 2) / sh, w / sw, h / sh, float(f[14])))
        samples.append(found)
    proc.wait()
    return samples


def _is_overlay(f) -> bool:
    """A face in the bottom half or a side strip, smaller than a close-up = webcam overlay on gameplay.
    A real talking head sits in the upper-middle of the frame."""
    cx, cy, _, h = f[:4]
    return h < 0.45 and (cy > 0.58 or cx < 0.25 or cx > 0.75)


def choose_layout(samples: list) -> tuple[str, dict]:
    """track = follow a big face, stack = facecam on top of gameplay, fit = whole frame on blurred background."""
    primaries = [max(s, key=lambda f: f[2] * f[3]) for s in samples if s]
    presence = len(primaries) / max(len(samples), 1)
    if presence < 0.3:
        return "fit", {}
    # majority vote, so stray detections (faces in the game, UI avatars) and head movement don't flip it
    overlay = [p for p in primaries if _is_overlay(p)]
    small = [p for p in primaries if p[3] < 0.13]
    if len(overlay) >= 0.6 * len(primaries) or len(small) >= 0.8 * len(primaries):
        pool = overlay if len(overlay) >= len(small) else small
        return "stack", {"face_h": statistics.median(p[3] for p in pool), "pool": "overlay" if pool is overlay else "small"}
    if statistics.median(p[3] for p in primaries) >= 0.13:
        return "track", {}
    return "fit", {}


def _follow(raw: list, n_frames: int, fps: float, dead: float, jump: float, follow: float = 0.18) -> np.ndarray:
    """Turn noisy per-sample positions into a smooth per-frame virtual-camera path."""
    known = [v for v in raw if v is not None]
    filled, last = [], known[0]
    for v in raw:  # hold the last known position through gaps
        last = v if v is not None else last
        filled.append(last)
    k = 2  # median filter kills one-sample flickers (two people, false detections)
    med = [statistics.median(filled[max(0, i - k):i + k + 1]) for i in range(len(filled))]
    target = np.interp(np.arange(n_frames) / fps, np.arange(len(med)) / SAMPLE_FPS, med)
    cam, out = target[0], np.empty(n_frames)
    for i, t in enumerate(target):
        d = t - cam
        if abs(d) > jump:  # scene cut / speaker switch / cam moved: cut, don't pan
            cam = t
        elif abs(d) > dead:
            cam += (d - np.sign(d) * dead) * follow
        out[i] = cam
    return out


def track_path(samples: list, info: dict, n_frames: int, fps: float) -> np.ndarray:
    """Per-frame horizontal crop center for the track layout."""
    W, H = info["width"], info["height"]
    cw = H * 9 / 16
    raw = [max(s, key=lambda f: f[2] * f[3])[0] * W if s else None for s in samples]
    if not any(v is not None for v in raw):
        return np.full(n_frames, W / 2)
    return np.clip(_follow(raw, n_frames, fps, 0.08 * cw, 0.45 * cw), cw / 2, W - cw / 2)


def stack_paths(samples: list, info: dict, extra: dict, n_frames: int, fps: float) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Facecam crop size plus per-frame center (x, y) for the top panel of the stack layout."""
    W, H = info["width"], info["height"]
    ok = _is_overlay if extra["pool"] == "overlay" else (lambda f: f[3] < 0.13)
    picks = [max((f for f in s if ok(f)), key=lambda f: f[2] * f[3], default=None) for s in samples]
    fh = extra["face_h"] * H
    top_aspect = OUT_W / STACK_TOP_H
    ch = min(H, fh * (3.2 if extra["face_h"] < 0.15 else 2.4))  # big facecams need less headroom
    cw = min(W, ch * top_aspect)
    ch = cw / top_aspect
    xs = _follow([p[0] * W if p else None for p in picks], n_frames, fps, 0.06 * cw, 0.5 * cw)
    ys = _follow([p[1] * H + fh * 0.2 if p else None for p in picks], n_frames, fps, 0.06 * ch, 0.5 * ch)
    return np.clip(xs, cw / 2, W - cw / 2), np.clip(ys, ch / 2, H - ch / 2), (cw, ch)


# ---------- frame composition ----------

def _cover(img, w, h):
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    r = cv2.resize(img, (int(np.ceil(iw * s)), int(np.ceil(ih * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def compose_track(frame, cx):
    H, W = frame.shape[:2]
    cw = int(round(H * 9 / 16))
    if cw >= W:
        return _cover(frame, OUT_W, OUT_H)
    x0 = int(round(min(max(cx - cw / 2, 0), W - cw)))
    return cv2.resize(frame[:, x0:x0 + cw], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)


def compose_fit(frame):
    # blur at 1/10 scale: same look, a fraction of the cost
    bg = cv2.GaussianBlur(_cover(frame, OUT_W // 10, OUT_H // 10), (0, 0), 4)
    bg = (cv2.resize(bg, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR) * 0.55).astype(np.uint8)
    H, W = frame.shape[:2]
    fh = int(round(OUT_W * H / W / 2) * 2)
    if fh > OUT_H:
        return _cover(frame, OUT_W, OUT_H)
    fg = cv2.resize(frame, (OUT_W, fh), interpolation=cv2.INTER_CUBIC if W < OUT_W else cv2.INTER_AREA)
    y0 = (OUT_H - fh) // 2
    bg[y0:y0 + fh] = fg
    return bg


def game_rect(info: dict) -> tuple:
    W, H = info["width"], info["height"]
    gw = min(W, H * OUT_W / (OUT_H - STACK_TOP_H))
    return int((W - gw) / 2), 0, int(gw), H


def compose_stack(frame, cam_center, cam_size, game):
    (cx, cy), (cw, ch) = cam_center, cam_size
    x, y = int(round(cx - cw / 2)), int(round(cy - ch / 2))
    top = cv2.resize(frame[y:y + int(ch), x:x + int(cw)], (OUT_W, STACK_TOP_H), interpolation=cv2.INTER_CUBIC)
    gx, gy, gw, gh = game
    bottom = cv2.resize(frame[gy:gy + gh, gx:gx + gw], (OUT_W, OUT_H - STACK_TOP_H), interpolation=cv2.INTER_CUBIC)
    out = np.vstack([top, bottom])
    out[STACK_TOP_H - 3:STACK_TOP_H + 3] = 0  # thin divider
    return out


# ---------- captions (ASS) ----------

CAPTION_Y = {"track": 1350, "fit": 1430, "stack": STACK_TOP_H}
HOOK_Y = {"track": 230, "fit": 400, "stack": 90}


def _ass_time(t: float) -> str:
    t = max(t, 0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _clean(word: str) -> str:
    w = re.sub(r"[^\w'?!%$&-]", "", word.strip()).upper()
    return w.replace("{", "").replace("}", "").replace("\\", "")


def build_ass(segments: list, clip: Clip, layout: str, captions: bool, hook: bool) -> str:
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Arial Black,104,&H00FFFFFF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,1,0,1,8,4,5,50,50,0,1
Style: Hook,Arial Black,70,&H00101010,&H000000FF,&H00FFFFFF,&H00000000,-1,0,0,0,100,100,0,0,3,20,0,8,90,90,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    dur = clip.end - clip.start
    if hook and clip.hook:
        events.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(min(3.2, dur))},Hook,,0,0,0,,"
                      f"{{\\pos(540,{HOOK_Y[layout]})\\fad(150,250)}}{clip.hook.replace('{', '').replace('}', '')}")

    if captions:
        words = []
        for seg in segments:
            if seg["end"] < clip.start or seg["start"] > clip.end:
                continue
            for w in seg["words"]:
                if w["start"] >= clip.start - 0.05 and w["end"] <= clip.end + 0.1:
                    text = _clean(w["word"])
                    if text:
                        words.append({"s": w["start"] - clip.start, "e": w["end"] - clip.start,
                                      "t": text, "stop": bool(re.search(r"[.?!,]$", w["word"].strip()))})
        groups, cur = [], []
        for w in words:
            if cur and (len(cur) >= 3 or len(" ".join(x["t"] for x in cur + [w])) > 16 or w["s"] - cur[-1]["e"] > 0.6):
                groups.append(cur)
                cur = []
            cur.append(w)
            if w["stop"]:
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)

        y = CAPTION_Y[layout]
        for gi, g in enumerate(groups):
            g_end = g[-1]["e"] + 0.35
            if gi + 1 < len(groups):
                nxt = groups[gi + 1][0]["s"]
                g_end = nxt if nxt - g[-1]["e"] < 1.0 else min(g_end, nxt)  # bridge short pauses, no flicker
            for wi, w in enumerate(g):
                s = w["s"] if wi else g[0]["s"]
                e = g[wi + 1]["s"] if wi + 1 < len(g) else g_end
                if e <= s:
                    continue
                parts = [f"{{\\c&H00FFFF&}}{x['t']}{{\\c&HFFFFFF&}}" if xi == wi else x["t"] for xi, x in enumerate(g)]
                pop = "\\fscx80\\fscy80\\t(0,90,\\fscx100\\fscy100)" if wi == 0 else ""
                events.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Cap,,0,0,0,,{{\\pos(540,{y}){pop}}}{' '.join(parts)}")
    return head + "\n".join(events) + "\n"


# ---------- render ----------

def render_clip(src: Path, info: dict, clip: Clip, segments: list, out_path: Path,
                layout: str = "auto", captions: bool = True, hook: bool = True, fps: float = 30,
                src_offset: float = 0.0, log=print) -> str:
    """src_offset: source-timeline time of src's first frame (non-zero when src is a downloaded section)."""
    start, dur = clip.start - src_offset, clip.end - clip.start
    fps = min(fps, info["fps"]) if info["fps"] > 1 else fps
    samples = detect_faces(src, info, start, dur)
    auto_layout, extra = choose_layout(samples)
    if layout == "auto":
        layout = auto_layout
    elif layout == "stack" and "face_h" not in extra:
        log("    no webcam overlay found, using 'fit' instead of 'stack'")
        layout = "fit"

    n_frames = int(dur * fps) + 2
    path = track_path(samples, info, n_frames, fps) if layout == "track" else None
    if layout == "stack":
        cam_x, cam_y, cam_size = stack_paths(samples, info, extra, n_frames, fps)
        game = game_rect(info)

    ass_name = out_path.stem + ".ass"
    (out_path.parent / ass_name).write_text(build_ass(segments, clip, layout, captions, hook), encoding="utf-8")

    W, H = info["width"], info["height"]
    dec = subprocess.Popen(
        [FFMPEG, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
         "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    err_log = out_path.with_suffix(".ffmpeg.log")
    with open(err_log, "w") as err:
        enc = subprocess.Popen(
            [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
             "-r", f"{fps}", "-i", "pipe:0", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
             "-map", "0:v:0", "-map", "1:a:0?", "-vf", f"subtitles={ass_name}",
             *video_encoder_args(), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
             "-shortest", "-movflags", "+faststart", out_path.name],
            stdin=subprocess.PIPE, stderr=err, cwd=out_path.parent,
        )
        size, i = W * H * 3, 0
        try:
            while True:
                buf = dec.stdout.read(size)
                if len(buf) < size:
                    break
                frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                if layout == "track":
                    out = compose_track(frame, path[min(i, n_frames - 1)])
                elif layout == "stack":
                    f = min(i, n_frames - 1)
                    out = compose_stack(frame, (cam_x[f], cam_y[f]), cam_size, game)
                else:
                    out = compose_fit(frame)
                enc.stdin.write(np.ascontiguousarray(out).tobytes())
                i += 1
        finally:
            enc.stdin.close()
            dec.wait()
            enc.wait()
    if enc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed rendering {out_path.name}: {err_log.read_text()[-800:]}")
    err_log.unlink(missing_ok=True)
    (out_path.parent / ass_name).unlink(missing_ok=True)
    return layout
