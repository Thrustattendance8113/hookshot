import gc
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from .audio import decode_pcm, load_loudness  # noqa: E402
from .utils import setup_cuda_dlls  # noqa: E402


def transcribe(video: Path, job_dir: Path, model_size: str = "large-v3-turbo", hotwords: str = "",
               log=print) -> list[dict]:
    """Word-timestamped transcript, cached in the job folder. Also caches the loudness curve."""
    cache = job_dir / f"transcript.v2.{model_size}.json"
    if cache.exists():
        log("Using cached transcript")
        return json.loads(cache.read_text(encoding="utf-8"))

    setup_cuda_dlls()
    from faster_whisper import WhisperModel

    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        device = "GPU"
    except Exception as e:  # missing CUDA libs etc. -> still works, just slower
        log(f"GPU transcription unavailable ({e}); falling back to CPU")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        device = "CPU"

    log(f"Transcribing on {device} with Whisper {model_size}...")
    # decode with FFmpeg rather than faster-whisper's PyAV path (version-fragile, and FFmpeg is already here)
    audio = decode_pcm(video)
    load_loudness(video, job_dir, audio)
    common = dict(
        word_timestamps=True, beam_size=5,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
        # names from the title (streamer, game, guest) get spelled right
        hotwords=hotwords or None,
    )
    # independent windows stop the repeated-phrase hallucinations Whisper gets on long streams.
    # (BatchedInferencePipeline is ~5x faster but its timestamp-free decoding dropped ~9% of real speech
    # from fast talkers in testing, which breaks captions and dead-air detection.)
    segments_iter, info = model.transcribe(audio, condition_on_previous_text=False, **common)
    segments, last_pct = [], -1
    for seg in segments_iter:
        words = [{"start": round(w.start, 2), "end": round(w.end, 2), "word": w.word, "p": round(w.probability, 2)}
                 for w in (seg.words or [])]
        segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip(), "words": words})
        pct = int(seg.end * 100 / max(info.duration, 1))
        if pct // 10 != last_pct:
            last_pct = pct // 10
            log(f"  transcribed {pct}%")

    del model
    gc.collect()  # free VRAM before the LLM step
    cache.write_text(json.dumps(segments), encoding="utf-8")
    log(f"Transcript: {len(segments)} segments, language={info.language}")
    return segments
