import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .audio import load_loudness
from .download import fetch, section
from .picker import find_clips
from .render import render_clip
from .thumbnail import make_thumbnails
from .transcribe import transcribe
from .utils import fmt_time, probe, slugify


def _link(url: str, t: float) -> str:
    if not url.startswith("http"):
        return url
    return f"{url}{'&' if '?' in url else '?'}t={int(t)}"


def run(url: str, num_clips: int = 5, min_len: float = 15, max_len: float = 60, layout: str = "auto",
        captions: bool = True, hook: bool = True, whisper_model: str = "large-v3-turbo",
        llm_model: str = "qwen3:8b", brand_safe: bool = True, thumbnails: bool = True,
        log=print) -> tuple[list[dict], list[dict], Path]:
    t0 = time.time()
    log("Step 1/4 - Getting the video")
    src = fetch(url, log=log)

    log("Step 2/4 - Transcribing speech")
    segments = transcribe(src.media_path, src.job_dir, whisper_model, f"{src.title} {src.uploader}".strip(), log=log)
    if not segments:
        raise RuntimeError("No speech found in this video, so there is nothing to clip.")
    loudness = load_loudness(src.media_path, src.job_dir)

    log("Step 3/4 - Scoring segments for virality")
    clips, runners = find_clips(segments, loudness, src.heatmap, src.duration, src.title, src.uploader,
                                num_clips, min_len, max_len, llm_model, brand_safe, log=log)

    log("Step 4/4 - Rendering vertical clips")
    out_dir = src.job_dir / time.strftime("clips_%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    if src.video_path is None:
        log(f"  downloading {len(clips)} HD sections in parallel...")
    with ThreadPoolExecutor(max_workers=4) as pool:  # only does work for long streams (sections)
        media_jobs = [pool.submit(section, src, c.start, c.end, log) for c in clips]
    results = []
    for n, c in enumerate(clips, 1):
        name = f"{n:02d}_{slugify(c.title)}.mp4"
        log(f"  [{n}/{len(clips)}] {fmt_time(c.start)}-{fmt_time(c.end)} \"{c.title}\"")
        log(f"      {c.reasoning}")
        try:
            media, offset = media_jobs[n - 1].result()
        except Exception as e:  # one bad section download shouldn't sink the other clips
            log(f"      skipped: couldn't download this section ({e})")
            continue
        used = render_clip(media, probe(media), c, segments, out_dir / name, layout, captions, hook,
                           src_offset=offset, log=log)
        thumbs = {}
        if thumbnails:
            try:
                thumbs = make_thumbnails(media, c.start - offset, c.end - c.start, c.thumb_text or c.hook or c.title,
                                         out_dir, Path(name).stem, loudness, c.start)
            except Exception as e:  # a thumbnail problem shouldn't lose the clip
                log(f"      thumbnails failed: {e}")
        results.append({**c.to_dict(), "file": str(out_dir / name), "layout": used, "thumbnails": thumbs,
                        "source_link": _link(src.url, c.start)})
    others = [{**r.to_dict(), "source_link": _link(src.url, r.start)} for r in runners]

    (out_dir / "clips.json").write_text(json.dumps({"clips": results, "runners_up": others}, indent=2), encoding="utf-8")
    posts = []
    for r in results:
        credit = f"Credit: {src.uploader} - {src.url}" if src.uploader else f"Source: {src.url}"
        posts.append(f"=== {Path(r['file']).name} (Virality {r['virality']}/100) ===\n{r['title']}\n\n"
                     f"{credit}\n{' '.join(r['hashtags'])}\n")
    (out_dir / "post_captions.txt").write_text("\n".join(posts), encoding="utf-8")
    try:
        from .publish import store as post_queue
        n = post_queue.add_clips(results, src.uploader, src.url)
        if n:
            log(f"Added {n} clip{'s' if n != 1 else ''} to the Post queue for review")
    except Exception as e:  # posting is optional; never fail a render over it
        log(f"(couldn't add clips to the Post queue: {e})")
    log(f"Done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")
    return results, others, out_dir
