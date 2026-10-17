"""The post queue and posting settings, as JSON files under data/ (gitignored). Credentials live in secrets/."""
import json
import threading
import time
import uuid
from pathlib import Path

from ..utils import JOBS_DIR, ROOT

DATA_DIR = ROOT / "data"
SECRETS_DIR = ROOT / "secrets"
QUEUE_FILE = DATA_DIR / "queue.json"
SETTINGS_FILE = DATA_DIR / "posting_settings.json"

DEFAULT_SETTINGS = {
    "times": ["09:00", "13:00", "19:00"],  # local time slots, one post per slot
    "youtube_privacy": "scheduled",  # scheduled (public at slot time) | unlisted | private
    "youtube_category": "24",  # 24 Entertainment, 20 Gaming
    "default_platforms": ["youtube"],
    "tiktok_privacy": "SELF_ONLY",  # unaudited TikTok apps can only post SELF_ONLY
    "tiktok_client_key": "",
    "tiktok_redirect_port": 8765,
}

_lock = threading.RLock()


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic: a crash mid-write never leaves a half-written queue


def settings() -> dict:
    with _lock:
        return {**DEFAULT_SETTINGS, **_read(SETTINGS_FILE, {})}


def save_settings(**changes) -> dict:
    with _lock:
        s = {**settings(), **changes}
        _write(SETTINGS_FILE, s)
        return s


def items() -> list[dict]:
    with _lock:
        return _read(QUEUE_FILE, [])


def get(item_id: str) -> dict | None:
    return next((i for i in items() if i["id"] == item_id), None)


def update(item_id: str, **changes) -> dict | None:
    with _lock:
        q = items()
        for i in q:
            if i["id"] == item_id:
                for k, v in changes.items():
                    if isinstance(v, dict) and isinstance(i.get(k), dict):
                        i[k] = {**i[k], **v}  # merge per-platform state
                    else:
                        i[k] = v
                _write(QUEUE_FILE, q)
                return i
    return None


def remove(item_id: str) -> None:
    with _lock:
        _write(QUEUE_FILE, [i for i in items() if i["id"] != item_id])


def _description(clip: dict, uploader: str, url: str) -> str:
    credit = f"Credit: {uploader} - {url}" if uploader else (f"Source: {url}" if url.startswith("http") else "")
    tags = " ".join(clip.get("hashtags") or [])
    return "\n\n".join(p for p in [clip.get("title", ""), credit, f"{tags} #Shorts".strip()] if p)


def add_clips(results: list[dict], uploader: str = "", url: str = "") -> int:
    """Queue freshly rendered clips for review. Skips files that are already queued."""
    with _lock:
        q = items()
        known = {i["file"] for i in q}
        platforms = settings()["default_platforms"]
        added = 0
        for r in results:
            if r["file"] in known or not Path(r["file"]).exists():
                continue
            thumbs = r.get("thumbnails") or {}
            q.append({
                "id": uuid.uuid4().hex[:10],
                "file": r["file"],
                "cover": (thumbs.get("covers") or [None])[0],
                "title": r.get("title", "")[:100],
                "description": _description(r, uploader, url),
                "tags": [h.lstrip("#") for h in r.get("hashtags") or []],
                "virality": r.get("virality"),
                "reasoning": r.get("reasoning", ""),
                "source_link": r.get("source_link", url),
                "platforms": list(platforms),
                "status": "review",  # review -> approved -> done | skipped | failed
                "slot": None,  # ISO local time it goes live
                "added": time.time(),
                "youtube": {},
                "tiktok": {},
            })
            added += 1
        _write(QUEUE_FILE, q)
        return added


def import_past_runs() -> int:
    """Queue clips from earlier Hookshot runs (jobs/*/clips_*/clips.json) that aren't queued yet."""
    total = 0
    for cj in sorted(JOBS_DIR.glob("*/clips_*/clips.json")):
        data = _read(cj, {})
        clips = data if isinstance(data, list) else data.get("clips", [])  # early runs saved a bare list
        info = _read(cj.parent.parent / "info.json", {})
        total += add_clips(clips, info.get("uploader", ""), info.get("url", ""))
    return total
