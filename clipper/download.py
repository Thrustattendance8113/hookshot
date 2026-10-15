import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yt_dlp
from yt_dlp.utils import download_range_func

from .audio import SR
from .utils import FFMPEG, JOBS_DIR, probe

FULL_VIDEO_MAX_MIN = 40  # longer than this: download audio to analyze, then only the picked sections in HD


@dataclass
class Source:
    id: str
    title: str
    uploader: str
    url: str
    duration: float
    media_path: Path  # what gets transcribed/analyzed (full video, or audio only for long streams)
    job_dir: Path
    video_path: Path | None = None  # full video if downloaded; None = fetch sections on demand
    heatmap: list = field(default_factory=list)  # [{start_time, end_time, value 0..1}] from "Most replayed"
    max_height: int = 1080


BASE_OPTS = {
    "quiet": True,
    "no_warnings": True,
    "noprogress": True,
    "noplaylist": True,
    "ffmpeg_location": os.path.dirname(FFMPEG),
    # YouTube needs a JS runtime for its signature challenge; Node is installed, Deno is optional
    "js_runtimes": {"node": {}, "deno": {}},
}


def _finished(job: Path, stem: str) -> Path | None:
    for p in job.glob(f"{stem}.*"):
        if p.suffix in (".mp4", ".mkv", ".webm", ".m4a", ".opus", ".mp3") and ".f" not in p.stem[len(stem):]:
            return p
    return None


def _progress(log, label):
    last = [-1]

    def hook(d):
        if d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            pct = int(d.get("downloaded_bytes", 0) * 100 / total) if total else 0
            if pct // 25 != last[0]:
                last[0] = pct // 25
                log(f"  {label} {pct}%")
    return hook


def _video_format(max_height: int) -> dict:
    # highest resolution up to max_height, any codec (FFmpeg decodes VP9/AV1 fine)
    return {"format": f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b",
            "format_sort": ["res", "fps", "vcodec:avc1"], "merge_output_format": "mp4"}


def _from_local(path: Path) -> Source:
    vid = path.stem[:40] + "-" + hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:8]
    job = JOBS_DIR / vid
    job.mkdir(parents=True, exist_ok=True)
    return Source(vid, path.stem, "", str(path), probe(path)["duration"], path, job, video_path=path)


def fetch(url_or_path: str, max_height: int = 1080, log=print) -> Source:
    """Get a video (or, for long streams, just its audio) plus the replay heatmap. Cached per video id."""
    p = Path(url_or_path.strip().strip('"'))
    if p.exists():
        return _from_local(p)

    url = url_or_path.strip()
    with yt_dlp.YoutubeDL(BASE_OPTS) as ydl:
        info = ydl.extract_info(url, download=False)

    job = JOBS_DIR / info["id"]
    job.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": info["id"],
        "title": info.get("title") or info["id"],
        "uploader": info.get("uploader") or info.get("channel") or "",
        "url": info.get("webpage_url") or url,
        "duration": info.get("duration") or 0,
        "view_count": info.get("view_count"),
        "heatmap": info.get("heatmap") or [],
    }
    (job / "info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    minutes = meta["duration"] / 60
    src = Source(meta["id"], meta["title"], meta["uploader"], meta["url"], float(meta["duration"]),
                 job / "unset", job, heatmap=meta["heatmap"], max_height=max_height)

    video = _finished(job, "video")
    if video:
        log(f"Using cached download for '{meta['title']}'")
        src.media_path = src.video_path = video
    elif minutes > FULL_VIDEO_MAX_MIN:
        audio = _finished(job, "audio")
        if audio:
            log(f"Using cached audio for '{meta['title']}'")
        else:
            log(f"Long stream ({minutes:.0f} min): downloading audio only to analyze it...")
            opts = {**BASE_OPTS, "format": "bestaudio[ext=m4a]/bestaudio", "outtmpl": str(job / "audio.%(ext)s"),
                    "progress_hooks": [_progress(log, "audio")]}
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            audio = _finished(job, "audio")
        src.media_path = audio
    else:
        log(f"Downloading '{meta['title']}' ({minutes:.0f} min)...")
        opts = {**BASE_OPTS, **_video_format(max_height), "outtmpl": str(job / "video.%(ext)s"),
                "progress_hooks": [_progress(log, "download")]}
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        src.media_path = src.video_path = _finished(job, "video")

    if not src.duration:
        src.duration = probe(src.media_path)["duration"]
    log(f"Replay heatmap: {'found' if meta['heatmap'] else 'not available for this video'}")
    return src


# ---------- HD sections for long streams ----------

def _pcm(path: Path, start: float, dur: float) -> np.ndarray:
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", f"{max(start, 0):.3f}", "-t", f"{dur:.3f}", "-i", str(path),
         "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.float32)


def _align(reference: Path, section: Path, guess: float) -> float:
    """Where in the source timeline the section's first frame really is, by matching audio.
    yt-dlp cuts sections on keyframes, so the true start can be a few seconds before the requested one."""
    search = 12.0
    win_start = max(guess - search, 0)
    ref = _pcm(reference, win_start, 2 * search + 8)
    probe_clip = _pcm(section, 0.5, 6)
    if len(probe_clip) < SR or len(ref) < len(probe_clip):
        return guess
    a = (probe_clip - probe_clip.mean()) / (probe_clip.std() + 1e-9)
    b = ref - ref.mean()
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    corr = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)[: len(b) - len(a) + 1]
    # normalize by local energy so loud passages don't win by default
    cs = np.concatenate([[0.0], np.cumsum(b.astype(np.float64) ** 2)])
    energy = np.sqrt(cs[len(a):] - cs[:-len(a)]) + 1e-9
    lag = int(np.argmax(corr / energy))
    return win_start + lag / SR - 0.5


def section(src: Source, start: float, end: float, log=print) -> tuple[Path, float]:
    """Full video if we have it, otherwise download just [start, end] in HD. Returns (path, source time of t=0)."""
    if src.video_path:
        return src.video_path, 0.0
    pad = 3.0
    s0, e0 = max(start - pad, 0), min(end + pad, src.duration or end + pad)
    sec_dir = src.job_dir / "sections"
    sec_dir.mkdir(exist_ok=True)
    stem = f"sec_{int(s0 * 10)}_{int(e0 * 10)}"
    path = _finished(sec_dir, stem)
    attempt = 0
    while path is None:
        attempt += 1
        for leftover in sec_dir.glob(f"{stem}.*"):
            leftover.unlink(missing_ok=True)
        opts = {**BASE_OPTS, **_video_format(src.max_height), "outtmpl": str(sec_dir / f"{stem}.%(ext)s"),
                "download_ranges": download_range_func(None, [(s0, e0)])}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([src.url])
        except yt_dlp.utils.DownloadError:
            if attempt >= 3:
                raise
            log(f"    section download failed, retrying ({attempt}/3)...")
            time.sleep(2 * attempt)
        path = _finished(sec_dir, stem)
    offset = _align(src.media_path, path, s0)
    if abs(offset - s0) > 10:
        log(f"    warning: section alignment looks off ({offset - s0:+.1f}s); using requested time")
        offset = s0
    return path, offset
