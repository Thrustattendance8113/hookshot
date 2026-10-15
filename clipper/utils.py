import glob
import os
import re
import shutil
import site
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT / "jobs"
MODELS_DIR = ROOT / "models"


def _find_exe(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    # winget installs FFmpeg here; a shell opened before the install won't have it on PATH yet
    pattern = os.path.join(
        os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin", f"{name}.exe"
    )
    matches = glob.glob(pattern)
    if matches:
        return matches[0]
    raise RuntimeError(f"{name} not found. Install it with: winget install Gyan.FFmpeg")


FFMPEG = _find_exe("ffmpeg")
FFPROBE = _find_exe("ffprobe")
# yt-dlp's partial (section) downloader only looks on PATH, not at ffmpeg_location
if os.path.dirname(FFMPEG) not in os.environ["PATH"]:
    os.environ["PATH"] = os.path.dirname(FFMPEG) + os.pathsep + os.environ["PATH"]


def setup_cuda_dlls() -> None:
    """Make the pip-installed cuBLAS/cuDNN DLLs visible to CTranslate2 on Windows."""
    for sp in site.getsitepackages():
        for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def probe(path: Path) -> dict:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate:format=duration", "-of", "default=nw=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    vals = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    num, den = vals.get("r_frame_rate", "30/1").split("/")
    return {
        "width": int(vals["width"]),
        "height": int(vals["height"]),
        "fps": float(num) / float(den or 1),
        "duration": float(vals.get("duration", 0) or 0),
    }


_nvenc_ok = None


def video_encoder_args() -> list[str]:
    """NVENC if the GPU encoder actually works, otherwise libx264."""
    global _nvenc_ok
    if _nvenc_ok is None:
        r = subprocess.run(
            [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True,
        )
        _nvenc_ok = r.returncode == 0
    if _nvenc_ok:
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "23", "-b:v", "0", "-maxrate", "12M", "-bufsize", "24M"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "21"]


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:max_len].strip("-") or "clip"


def fmt_time(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
