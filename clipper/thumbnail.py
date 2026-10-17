"""Thumbnails for clips: pick the most expressive sharp frame, cut the person out, add bold text.

Outputs per clip:
  <stem>_cover1..3.jpg  1080x1920 covers for Shorts / TikTok / Reels (three different frames to choose from)
  <stem>_youtube.jpg    1280x720 YouTube thumbnail

Also usable on any video:  python -m clipper.thumbnail clip.mp4 --text "HE DID WHAT"
"""
import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .audio import HOP
from .utils import FFMPEG, MODELS_DIR, probe

SEG_MODEL = MODELS_DIR / "u2net_human_seg.onnx"
SEG_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx"
YUNET = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
COVER, YOUTUBE = (1080, 1920), (1280, 720)
FONTS = ["C:/Windows/Fonts/ariblk.ttf", "C:/Windows/Fonts/impact.ttf", "/System/Library/Fonts/Supplemental/Arial Black.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
HIGHLIGHT, WHITE = (255, 214, 10), (255, 255, 255)
STOP = {"THE", "A", "AN", "AND", "OR", "TO", "OF", "IN", "ON", "IS", "IT", "HE", "SHE", "I", "YOU", "MY", "HIS", "HER",
        "THIS", "THAT", "FOR", "AT", "BE", "WAS", "ARE", "WITH", "ME", "WE", "SO"}

_session = None


# ---------- person cutout (U2-Net human segmentation, CPU via onnxruntime) ----------

def _seg_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        if not SEG_MODEL.exists():
            SEG_MODEL.parent.mkdir(exist_ok=True)
            SEG_MODEL.write_bytes(requests.get(SEG_URL, timeout=300).content)
        _session = ort.InferenceSession(str(SEG_MODEL), providers=["CPUExecutionProvider"])
    return _session


def person_mask(img: Image.Image) -> np.ndarray:
    """0-1 float mask of people in img (same size)."""
    sess = _seg_session()
    x = np.asarray(img.convert("RGB").resize((320, 320), Image.LANCZOS), np.float32)
    x = x / max(float(x.max()), 1.0)
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)
    m = Image.fromarray((out * 255).astype(np.uint8)).resize(img.size, Image.LANCZOS)
    return np.asarray(m, np.float32) / 255


# ---------- frame selection ----------

def _frames(media: Path, start: float, dur: float, fps: float, width: int):
    info = probe(media)
    h = int(round(width * info["height"] / info["width"] / 2) * 2)
    proc = subprocess.Popen(
        [FFMPEG, "-v", "error", "-ss", f"{max(start, 0):.3f}", "-t", f"{dur:.3f}", "-i", str(media),
         "-vf", f"fps={fps},scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    size = width * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, width, 3)
    proc.wait()


def _rank(v: np.ndarray) -> np.ndarray:
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.linspace(0, 1, len(v)) if len(v) > 1 else [1.0]
    return r


def pick_frames(media: Path, t0: float, dur: float, loudness: np.ndarray | None = None, abs_t0: float = 0.0,
                n: int = 3, min_spacing: float = 1.5) -> list[tuple[float, tuple | None]]:
    """Best n moments (seconds from t0 in media) as (t, face) with face = normalized (cx, cy, w, h) or None.
    Scores sharpness, face size, frontal-ness, exposure and loudness (reactions = expressive faces)."""
    import cv2
    fps, width = 4.0, 640
    lead = min(0.6, dur * 0.1)  # skip the very first/last instants (cuts, half-blinks into the clip)
    rows = []
    det = None
    for k, fr in enumerate(_frames(media, t0 + lead, max(dur - 2 * lead, 0.5), fps, width)):
        h, w = fr.shape[:2]
        if det is None:
            det = cv2.FaceDetectorYN.create(str(YUNET), "", (w, h), 0.6, 0.3, 20)
        _, faces = det.detect(fr)
        # confident faces that are fully inside the frame (a face hanging off the edge makes a bad thumbnail)
        cands = [((f[0] + f[2] / 2) / w, (f[1] + f[3] / 2) / h, f[2] / w, f[3] / h, float(f[14]))
                 for f in (faces if faces is not None else [])
                 if f[14] >= 0.75 and f[0] >= -2 and f[1] >= -2 and f[0] + f[2] <= w + 2 and f[1] + f[3] <= h + 2]
        t = lead + k / fps
        loud = 0.0
        if loudness is not None and len(loudness):
            i = int((abs_t0 + t) / HOP)
            loud = float(np.mean(loudness[max(i - 3, 0):i + 4])) if i < len(loudness) else 0.0
        rows.append({"t": t, "cands": cands, "frame": cv2.resize(fr, (w // 2, h // 2)), "loud": loud})
    if not rows:
        return [(dur / 2, None)]
    # follow the face that stays put across the clip (the streamer / speaker), not whatever is biggest in one
    # frame: game scenes and posters produce one-off false detections
    biggest = [max(r["cands"], key=lambda f: f[2] * f[3]) for r in rows if r["cands"]]
    anchor = (float(np.median([f[0] for f in biggest])), float(np.median([f[1] for f in biggest]))) if biggest else None
    for r in rows:
        r["face"], r["conf"] = None, 0.0
        if r["cands"] and anchor:
            f = min(r["cands"], key=lambda f: np.hypot(f[0] - anchor[0], f[1] - anchor[1]) - 0.5 * f[3])
            if np.hypot(f[0] - anchor[0], f[1] - anchor[1]) < 0.25:
                r["face"], r["conf"] = f[:4], f[4]
        fr = r.pop("frame")
        fh_, fw_ = fr.shape[:2]
        region = fr
        if r["face"]:
            cx, cy, fw, fh = r["face"]
            x0, y0 = int(max((cx - fw / 2) * fw_, 0)), int(max((cy - fh / 2) * fh_, 0))
            sub = fr[y0:y0 + int(fh * fh_), x0:x0 + int(fw * fw_)]
            region = sub if sub.shape[0] > 6 and sub.shape[1] > 6 else fr
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        r.update(sharp=cv2.Laplacian(gray, cv2.CV_64F).var(), bright=float(gray.mean()),
                 size=r["face"][3] if r["face"] else 0.0)
    sharp, size, loud = (_rank(np.array([r[k] for r in rows])) for k in ("sharp", "size", "loud"))
    any_face = any(r["face"] for r in rows)
    for r, s, z, l in zip(rows, sharp, size, loud):
        exposure = 1 - min(abs(r["bright"] - 125) / 125, 1)
        r["score"] = 0.3 * s + 0.25 * l + 0.25 * z + 0.1 * r["conf"] + 0.1 * exposure
        if any_face and not r["face"]:
            r["score"] -= 0.5
    picked = []
    for r in sorted(rows, key=lambda r: -r["score"]):
        if all(abs(r["t"] - p["t"]) >= min_spacing for p in picked):
            picked.append(r)
        if len(picked) >= n:
            break
    return [(p["t"], p["face"]) for p in picked]


def grab(media: Path, t: float) -> Image.Image:
    png = subprocess.run([FFMPEG, "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", str(media), "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "pipe:1"], capture_output=True, check=True).stdout
    from io import BytesIO
    return Image.open(BytesIO(png)).convert("RGB")


# ---------- design ----------

def _crop(img: Image.Image, face, size: tuple, face_frac: float, face_pos: tuple, max_upscale: float):
    """Crop to size's aspect so the face is face_frac of the height at face_pos; returns (image, face_x_in_crop)."""
    W, H = img.size
    aspect = size[0] / size[1]
    if face:
        fh = face[3] * H
        ch = max(fh / face_frac, size[1] / max_upscale)
    else:
        ch = H
    ch = min(ch, H, W / aspect)
    cw = ch * aspect
    fx, fy = (face[0] * W, face[1] * H) if face else (W / 2, H / 2)
    x0 = min(max(fx - face_pos[0] * cw, 0), W - cw)
    y0 = min(max(fy - face_pos[1] * ch, 0), H - ch)
    out = img.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize(size, Image.LANCZOS)
    return out, ((fx - x0) / cw if face else 0.5), ((fy - y0) / ch if face else 0.5)


def _font(px: int):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, px)
    return ImageFont.load_default(px)


def thumb_words(text: str, max_words: int = 4) -> list[str]:
    words = re.sub(r"[^\w'!?$%#-]+", " ", text).upper().split()[:max_words]
    while len(words) > 2 and words[-1] in STOP | {"AREN'T", "ISN'T", "WAS", "WERE", "WILL", "CAN", "TO", "BE"}:
        words.pop()  # "KIDS AREN'T AFRAID TO" -> "KIDS AREN'T AFRAID"
    return words or ["WATCH", "THIS"]


def _layout(words: list[str], font, max_w: int) -> list[list[str]]:
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        if cur and font.getlength(test) > max_w:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def draw_text(img: Image.Image, words: list[str], box: tuple, align: str = "center") -> None:
    """Biggest font that fits the box; one keyword in yellow; thick black stroke + drop shadow."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    key = max((i for i, w in enumerate(words) if w not in STOP), key=lambda i: len(words[i]), default=len(words) - 1)
    px = int(bh * 0.6)
    while px > 24:
        font = _font(px)
        lines = _layout(words, font, bw)
        line_h = int(px * 1.08)
        if len(lines) * line_h <= bh and all(font.getlength(" ".join(l)) <= bw for l in lines):
            break
        px = int(px * 0.92)
    stroke = max(4, int(px * 0.09))
    draw = ImageDraw.Draw(img)
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    y = y0 + (bh - len(lines) * line_h) // 2
    idx = 0
    placed = []
    for line in lines:
        lw = font.getlength(" ".join(line))
        x = x0 + (bw - lw) / 2 if align == "center" else x0
        for w in line:
            placed.append((x, y, w, idx == key))
            x += font.getlength(w + " ")
            idx += 1
        y += line_h
    off = max(4, px // 14)
    for x, y, w, _ in placed:
        sdraw.text((x + off, y + off), w, font=font, fill=(0, 0, 0, 170), stroke_width=stroke, stroke_fill=(0, 0, 0, 170))
    img.paste(Image.alpha_composite(img.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(off))).convert("RGB"))
    for x, y, w, hl in placed:
        draw.text((x, y), w, font=font, fill=HIGHLIGHT if hl else WHITE, stroke_width=stroke, stroke_fill=(0, 0, 0))


def _sticker_layers(mask: np.ndarray, r: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """(person, white outline, soft shadow) alpha masks; OpenCV morphology is ~100x faster than PIL's MaxFilter."""
    import cv2
    m8 = (mask * 255).astype(np.uint8)
    grown = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    outline = cv2.GaussianBlur(grown, (0, 0), 1.5)
    shadow = cv2.GaussianBlur(grown, (0, 0), r * 3) * 0.75
    person = cv2.GaussianBlur(m8, (0, 0), 0.8)
    return tuple(Image.fromarray(a.astype(np.uint8)) for a in (person, outline, shadow))


def _apply_sticker(bg: Image.Image, subject: Image.Image, mask: np.ndarray, r: int) -> Image.Image:
    person, outline, shadow = _sticker_layers(mask, r)
    canvas = bg.copy()
    canvas.paste(Image.new("RGB", bg.size, (0, 0, 0)), (r // 2, r), shadow)
    canvas.paste(Image.new("RGB", bg.size, WHITE), (0, 0), outline)
    canvas.paste(subject, (0, 0), person)
    return canvas


def _cover_from_cutout(frame: Image.Image, face, size: tuple, face_pos: tuple = (0.5, 0.34),
                       face_frac: float = 0.28) -> Image.Image | None:
    """For faces the crop can't frame (webcam overlay in a corner): cut the person out and place them big and
    centered over a blurred, darkened version of the scene, fading out below the shoulders."""
    W, H = frame.size
    fx, fy, fh = face[0] * W, face[1] * H, face[3] * H
    rw, rh = fh * 3.4, fh * 3.0
    rx0, ry0 = max(fx - rw / 2, 0), max(fy - fh * 1.1, 0)
    rx1, ry1 = min(rx0 + rw, W), min(ry0 + rh, H)
    region = frame.crop((int(rx0), int(ry0), int(rx1), int(ry1)))
    mask = person_mask(region)
    # webcam overlays often get segmented as one big box; keep a soft head-and-shoulders shape around the face
    yy, xx = np.mgrid[0:region.height, 0:region.width]
    cx, cy = fx - rx0, fy - ry0 + fh * 0.9
    d = np.sqrt(((xx - cx) / (fh * 1.55)) ** 2 + ((yy - cy) / (fh * 2.1)) ** 2)
    mask = mask * np.clip((1.15 - d) / 0.3, 0, 1)
    mask = np.clip((mask - 0.35) / 0.3, 0, 1)  # crisper edge than the raw segmentation
    if (mask > 0.5).mean() < 0.05:
        return None
    scale = min(size[1] * face_frac / fh, 4.5)
    sw, sh = int(region.width * scale), int(region.height * scale)
    region = region.resize((sw, sh), Image.LANCZOS)
    mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((sw, sh), Image.LANCZOS), np.float32) / 255
    fade = np.clip((sh - np.arange(sh)) / (sh * 0.22), 0, 1)[:, None]  # soft bottom edge instead of a hard cut
    mask *= fade
    px = int(size[0] * face_pos[0] - (fx - rx0) * scale)
    py = int(size[1] * face_pos[1] - (fy - ry0) * scale)

    bg = frame.copy()
    bw = int(min(W, H * size[0] / size[1]))
    bg = bg.crop((int(min(max(fx - bw / 2, 0), W - bw)), 0, int(min(max(fx - bw / 2, 0), W - bw)) + bw, H))
    bg = bg.resize(size, Image.LANCZOS).filter(ImageFilter.GaussianBlur(size[0] / 40))
    bg = ImageEnhance.Brightness(ImageEnhance.Color(bg).enhance(1.3)).enhance(0.5)

    full_subject = Image.new("RGB", size)
    full_mask = np.zeros(size[::-1], np.float32)
    full_subject.paste(ImageEnhance.Sharpness(ImageEnhance.Color(region).enhance(1.25)).enhance(1.8), (px, py))
    x0, y0 = max(px, 0), max(py, 0)
    x1, y1 = min(px + sw, size[0]), min(py + sh, size[1])
    if x1 <= x0 or y1 <= y0:
        return None
    full_mask[y0:y1, x0:x1] = mask[y0 - py:y1 - py, x0 - px:x1 - px]
    return _apply_sticker(bg, full_subject, full_mask, max(6, int(size[0] * 0.009)))


def _vignette(img: Image.Image, strength: float = 0.45) -> Image.Image:
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    v = 1 - strength * np.clip(d - 0.55, 0, 1)
    return Image.fromarray((np.asarray(img, np.float32) * v[..., None]).clip(0, 255).astype(np.uint8))


def design(frame: Image.Image, face, words: list[str], size: tuple) -> Image.Image:
    vertical = size[1] > size[0]
    if vertical:
        img, fx, fy = _crop(frame, face, size, face_frac=0.22, face_pos=(0.5, 0.34), max_upscale=2.6)
    else:
        img, fx, fy = _crop(frame, face, size, face_frac=0.45, face_pos=(0.70, 0.45), max_upscale=2.2)

    canvas = None
    if face and vertical and not (0.18 < fy < 0.48):
        canvas = _cover_from_cutout(frame, face, size)
        if canvas is not None:
            fx, fy = 0.5, 0.34
    elif face and not vertical and not (0.25 < fy < 0.68):
        # face pinned to an edge (webcam in a corner): place the cut-out person on the right, text on the left
        canvas = _cover_from_cutout(frame, face, size, face_pos=(0.72, 0.42), face_frac=0.42)
        if canvas is not None:
            fx, fy = 0.72, 0.42
    if canvas is None:
        pop = ImageEnhance.Contrast(ImageEnhance.Color(img).enhance(1.3)).enhance(1.15)
        mask = person_mask(img) if face else np.zeros(img.size[::-1], np.float32)
        if 0.02 < float((mask > 0.5).mean()) < 0.9:
            # sticker look: dark blurred background, white outline + soft shadow around the person
            bg = ImageEnhance.Brightness(pop.filter(ImageFilter.GaussianBlur(size[0] / 300))).enhance(0.55)
            canvas = _apply_sticker(bg, ImageEnhance.Sharpness(pop).enhance(1.6), mask, max(6, int(size[0] * 0.009)))
        else:
            canvas = ImageEnhance.Sharpness(pop).enhance(1.4)
    canvas = _vignette(canvas)

    w, h = size
    if vertical:
        box = (int(w * 0.07), int(h * 0.60), int(w * 0.87), int(h * 0.80))  # clear of TikTok's right-side buttons
        if face and fy > 0.5:  # face ended up low: put the text above it instead of on it
            box = (int(w * 0.07), int(h * 0.10), int(w * 0.87), int(h * 0.30))
        draw_text(canvas, words, box, "center")
    else:
        left = fx > 0.5
        box = (int(w * 0.04), int(h * 0.12), int(w * 0.52), int(h * 0.88)) if left else \
              (int(w * 0.48), int(h * 0.12), int(w * 0.96), int(h * 0.88))
        if not face:
            box = (int(w * 0.06), int(h * 0.55), int(w * 0.94), int(h * 0.92))
        draw_text(canvas, words, box, "left" if face else "center")
    return canvas


def make_thumbnails(media: Path, t0: float, dur: float, text: str, out_dir: Path, stem: str,
                    loudness: np.ndarray | None = None, abs_t0: float = 0.0, covers: int = 3) -> dict:
    """t0/dur locate the clip inside media; abs_t0 is the same moment on the loudness timeline."""
    words = thumb_words(text)
    picks = pick_frames(media, t0, dur, loudness, abs_t0, n=covers)
    frames = [(grab(media, t0 + t), face) for t, face in picks]
    out = {"covers": [], "youtube": None}
    for i, (frame, face) in enumerate(frames, 1):
        p = out_dir / f"{stem}_cover{i}.jpg"
        design(frame, face, words, COVER).save(p, quality=92)
        out["covers"].append(str(p))
    p = out_dir / f"{stem}_youtube.jpg"
    design(frames[0][0], frames[0][1], words, YOUTUBE).save(p, quality=92)
    out["youtube"] = str(p)
    return out


def main():
    ap = argparse.ArgumentParser(prog="python -m clipper.thumbnail", description="Make thumbnails for a video clip.")
    ap.add_argument("video")
    ap.add_argument("--text", required=True, help="2-4 punchy words")
    ap.add_argument("--start", type=float, default=0, help="only look from this second")
    ap.add_argument("--duration", type=float, help="only look this many seconds")
    ap.add_argument("--out", help="output folder (default: next to the video)")
    a = ap.parse_args()
    video = Path(a.video)
    dur = a.duration or probe(video)["duration"] - a.start
    out = Path(a.out) if a.out else video.parent
    out.mkdir(parents=True, exist_ok=True)
    res = make_thumbnails(video, a.start, dur, a.text, out, video.stem)
    print("\n".join(res["covers"] + [res["youtube"]]))


if __name__ == "__main__":
    main()
