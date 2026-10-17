"""Posting slots: each approved clip takes the next free daily time slot."""
from datetime import datetime, timedelta

MIN_LEAD = timedelta(minutes=20)  # time to upload and process before going live


def parse_times(times: list[str] | str) -> list[tuple[int, int]]:
    if isinstance(times, str):
        times = [t for t in times.replace(";", ",").split(",")]
    out = []
    for t in times:
        t = t.strip().lower()
        if not t:
            continue
        pm = t.endswith("pm")
        am = t.endswith("am")
        t = t.rstrip("apm").strip()
        h, _, m = t.partition(":")
        h, m = int(h), int(m or 0)
        if pm and h < 12:
            h += 12
        if am and h == 12:
            h = 0
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError(f"bad time: {t}")
        out.append((h, m))
    if not out:
        raise ValueError("no posting times")
    return sorted(set(out))


def next_slot(times: list[str], taken: list[str], now: datetime | None = None) -> datetime:
    """Earliest daily slot at least MIN_LEAD from now that no other clip has claimed."""
    now = (now or datetime.now().astimezone()).replace(second=0, microsecond=0)
    taken_set = {datetime.fromisoformat(t).replace(second=0, microsecond=0) for t in taken if t}
    hm = parse_times(times)
    day = now.date()
    for _ in range(366):
        for h, m in hm:
            # naive local -> aware via the OS, so each date gets its own DST offset
            slot = datetime(day.year, day.month, day.day, h, m).astimezone()
            if slot >= now + MIN_LEAD and slot not in taken_set:
                return slot
        day += timedelta(days=1)
    raise RuntimeError("no free slot within a year")
