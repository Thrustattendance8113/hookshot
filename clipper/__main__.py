import argparse

from .pipeline import run


def main():
    ap = argparse.ArgumentParser(prog="python -m clipper", description="Cut a long video into viral vertical clips.")
    ap.add_argument("url", help="YouTube link or path to a local video file")
    ap.add_argument("-n", "--clips", type=int, default=5, help="number of clips (default 5)")
    ap.add_argument("--min", type=float, default=15, help="minimum clip length in seconds")
    ap.add_argument("--max", type=float, default=60, help="maximum clip length in seconds")
    ap.add_argument("--layout", choices=["auto", "track", "stack", "fit"], default="auto")
    ap.add_argument("--no-captions", action="store_true")
    ap.add_argument("--no-hook", action="store_true")
    ap.add_argument("--no-thumbnails", action="store_true")
    ap.add_argument("--allow-unsafe", action="store_true", help="don't penalize slurs / explicit content")
    ap.add_argument("--whisper", default="large-v3-turbo", help="Whisper model (large-v3-turbo, large-v3, medium)")
    ap.add_argument("--llm", default="qwen3:8b", help="Ollama model used to pick clips")
    a = ap.parse_args()
    run(a.url, a.clips, a.min, a.max, a.layout, not a.no_captions, not a.no_hook, a.whisper, a.llm,
        not a.allow_unsafe, not a.no_thumbnails)


if __name__ == "__main__":
    main()
