import subprocess
from pathlib import Path

import numpy as np

from .utils import FFMPEG

SR = 16000
HOP = 0.1  # seconds per loudness frame


def decode_pcm(video: Path) -> np.ndarray:
    """Mono 16 kHz float32 audio via FFmpeg."""
    pcm = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(pcm, np.float32)


def loudness_db(pcm: np.ndarray) -> np.ndarray:
    hop = int(SR * HOP)
    n = len(pcm) // hop
    frames = pcm[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-6)


def load_loudness(video: Path, job_dir: Path, pcm: np.ndarray | None = None) -> np.ndarray:
    """Loudness per HOP seconds, cached in the job folder."""
    cache = job_dir / "loudness.npy"
    if cache.exists():
        return np.load(cache)
    db = loudness_db(pcm if pcm is not None else decode_pcm(video))
    np.save(cache, db)
    return db
