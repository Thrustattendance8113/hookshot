"""Background worker: uploads approved clips. YouTube right after approval (scheduled via publishAt);
TikTok at the slot time, since its API can't schedule (so Hookshot must be running then)."""
import threading
import traceback
from datetime import datetime, timedelta

from . import store, tiktok, youtube
from .schedule import next_slot

MAX_ATTEMPTS = 3
_wake = threading.Event()
_started = False
_busy = threading.Lock()


def now() -> datetime:
    return datetime.now().astimezone()


def _slot(item) -> datetime | None:
    return datetime.fromisoformat(item["slot"]) if item.get("slot") else None


def taken_slots(exclude: str | None = None) -> list[str]:
    t = now()
    return [i["slot"] for i in store.items() if i.get("slot") and i["id"] != exclude
            and i["status"] in ("approved", "done") and datetime.fromisoformat(i["slot"]) >= t - timedelta(hours=1)]


def approve(item_id: str, title: str, description: str, platforms: list[str], when: str = "next") -> dict:
    """Approve a clip: claim the next free slot (or post now) and wake the worker."""
    s = store.settings()
    slot = now() + timedelta(minutes=2) if when == "now" else next_slot(s["times"], taken_slots(item_id))
    item = store.update(item_id, title=title.strip()[:100], description=description.strip()[:5000],
                        platforms=platforms, status="approved", slot=slot.isoformat(timespec="minutes"))
    kick()
    return item


def unapprove(item_id: str) -> None:
    """Back to review. An already-uploaded YouTube video is kept but made private and unscheduled."""
    item = store.get(item_id)
    if not item:
        return
    yt = item.get("youtube") or {}
    if yt.get("id") and yt.get("state") == "scheduled":
        yt["state"] = youtube.set_schedule(yt["id"], None)
    store.update(item_id, status="review", slot=None, youtube=yt)


def skip(item_id: str) -> None:
    store.update(item_id, status="skipped")


def kick() -> None:
    _wake.set()


def _platform_done(item, p) -> bool:
    st = item.get(p) or {}
    if st.get("final_error"):
        return True
    if p == "youtube":
        return bool(st.get("id")) and st.get("state") != "unscheduled"
    return st.get("state") in ("PUBLISH_COMPLETE", "FAILED")


def _fail(item_id, platform, st, err, log):
    st = {**st, "error": str(err)[:300], "attempts": st.get("attempts", 0) + 1}
    if st["attempts"] >= MAX_ATTEMPTS:
        st["final_error"] = True
    log(f"[post queue] {platform} failed for {item_id}: {err}")
    store.update(item_id, **{platform: st})


def tick(log=print) -> None:
    if not _busy.acquire(blocking=False):
        return
    try:
        s = store.settings()
        t = now()
        for item in store.items():
            if item["status"] != "approved":
                continue
            slot = _slot(item)
            iid = item["id"]

            yt = item.get("youtube") or {}
            if "youtube" in item["platforms"] and not yt.get("final_error") and youtube.is_connected():
                privacy = s["youtube_privacy"]
                # scheduled posts need lead time for YouTube; inside 15 minutes just publish now
                publish_at = slot if privacy == "scheduled" and slot and slot - t > timedelta(minutes=15) else None
                try:
                    if not yt.get("id"):
                        res = youtube.upload(item, privacy, publish_at, s["youtube_category"], log)
                        store.update(iid, youtube={**res, "error": None})
                        log(f"[post queue] YouTube {res['state']}: {res['url']}")
                    elif yt.get("state") == "unscheduled":
                        state = youtube.set_schedule(yt["id"], publish_at)
                        store.update(iid, youtube={"state": state if publish_at else "private", "error": None})
                except Exception as e:
                    _fail(iid, "youtube", yt, e, log)

            tk = item.get("tiktok") or {}
            if "tiktok" in item["platforms"] and not tk.get("final_error") and tiktok.is_connected():
                try:
                    if not tk.get("publish_id") and slot and slot <= t:
                        pid = tiktok.post(item, s["tiktok_privacy"])
                        store.update(iid, tiktok={"publish_id": pid, "state": "PROCESSING_UPLOAD", "error": None})
                        log(f"[post queue] TikTok post started for {iid}")
                    elif tk.get("publish_id") and tk.get("state") not in ("PUBLISH_COMPLETE", "FAILED"):
                        st = tiktok.status(tk["publish_id"])
                        upd = {"state": st.get("status")}
                        if st.get("fail_reason"):
                            upd["error"] = st["fail_reason"]
                        ids = st.get("publicaly_available_post_id") or []
                        if ids:
                            upd["url"] = f"https://www.tiktok.com/video/{ids[0]}"
                        store.update(iid, tiktok=upd)
                except Exception as e:
                    _fail(iid, "tiktok", tk, e, log)

            item = store.get(iid)
            if item and all(_platform_done(item, p) for p in item["platforms"]):
                failed = any((item.get(p) or {}).get("final_error") or (item.get(p) or {}).get("state") == "FAILED"
                             for p in item["platforms"])
                store.update(iid, status="failed" if failed else "done")
    except Exception:
        log("[post queue] worker error:\n" + traceback.format_exc())
    finally:
        _busy.release()


def start(log=print, interval: float = 30) -> None:
    """Run tick() every `interval` seconds (or right away after an approval) on a daemon thread."""
    global _started
    if _started:
        return
    _started = True

    def loop():
        while True:
            tick(log)
            _wake.wait(interval)
            _wake.clear()

    threading.Thread(target=loop, daemon=True, name="post-queue").start()
