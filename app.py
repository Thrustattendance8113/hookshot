import html
import os
import sys
import threading
import time
import traceback
from urllib.parse import quote

# Hookshot collects nothing (see PRIVACY_POLICY.md); Gradio would otherwise send anonymous usage analytics
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr  # noqa: E402

from clipper.pipeline import run
from clipper.publish import ui as post_queue
from clipper.publish import worker as post_worker
from clipper.utils import JOBS_DIR, fmt_time

LABELS = [("hook", "Hook (first 3s)"), ("emotion", "Emotion"), ("keywords", "Keywords"),
          ("pacing", "Pacing / no dead air"), ("story", "Payoff & context"), ("replay", "Most replayed"),
          ("safety", "Brand safety")]

CSS = """
<style>
.vc-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:18px}
.vc-card{border:1px solid var(--border-color-primary);border-radius:14px;overflow:hidden;background:var(--block-background-fill);color:var(--body-text-color);display:flex;flex-direction:column}
.vc-card video{width:100%;aspect-ratio:9/16;max-height:520px;background:#000;display:block}
.vc-body{padding:14px 16px 16px;display:flex;flex-direction:column;gap:8px}
.vc-top{display:flex;gap:12px;align-items:center}
.vc-badge{flex:none;width:58px;height:58px;border-radius:50%;display:grid;place-items:center;font:800 22px/1 system-ui;color:#fff}
.vc-badge small{display:block;font-size:9px;font-weight:600;opacity:.85;letter-spacing:.04em}
.vc-title{font:700 16px/1.25 system-ui;margin:0}
.vc-meta{font-size:12px;opacity:.7}
.vc-meta a{color:inherit}
.vc-reason{font-size:13.5px;line-height:1.4;margin:0;font-weight:600}
.vc-why{font-size:12.5px;line-height:1.4;margin:0;opacity:.8;font-style:italic}
.vc-row{display:grid;grid-template-columns:128px 1fr 28px;gap:8px;align-items:center;font-size:12px}
.vc-bar{height:7px;border-radius:4px;background:var(--border-color-primary);overflow:hidden}
.vc-bar i{display:block;height:100%;border-radius:4px}
.vc-tags{font-size:12px;opacity:.75}
.vc-runners{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px}
.vc-runners td,.vc-runners th{padding:6px 8px;border-bottom:1px solid var(--border-color-primary);text-align:left;vertical-align:top}
.vc-thumbs{display:flex;gap:6px;align-items:flex-end}
.vc-thumbs a{display:block;border-radius:6px;overflow:hidden;border:1px solid var(--border-color-primary)}
.vc-thumbs img{display:block;height:120px}
.vc-thumbs a.yt img{height:68px}
.vc-pill{display:inline-block;min-width:34px;text-align:center;padding:2px 6px;border-radius:9px;color:#fff;font-weight:700}
</style>
"""


def _color(v: float) -> str:
    return "#16a34a" if v >= 80 else "#ca8a04" if v >= 65 else "#ea580c" if v >= 50 else "#dc2626"


def _file_url(path: str) -> str:
    return "/gradio_api/file=" + quote(path.replace("\\", "/"))


def _thumb_strip(r: dict) -> str:
    t = r.get("thumbnails") or {}
    if not t:
        return ""
    imgs = "".join(f"<a href='{_file_url(p)}' target='_blank' title='Cover {i} (1080x1920)'><img src='{_file_url(p)}'></a>"
                   for i, p in enumerate(t.get("covers", []), 1))
    if t.get("youtube"):
        imgs += (f"<a class='yt' href='{_file_url(t['youtube'])}' target='_blank' title='YouTube thumbnail (1280x720)'>"
                 f"<img src='{_file_url(t['youtube'])}'></a>")
    return f"<div class='vc-meta'>Thumbnails (click to open full size)</div><div class='vc-thumbs'>{imgs}</div>"


def render_cards(results: list, runners: list, out_dir) -> str:
    cards = []
    for r in results:
        v = r["virality"]
        bars = "".join(
            f"<div class='vc-row'><span>{label}</span><div class='vc-bar'><i style='width:{r['breakdown'][k]}%;"
            f"background:{_color(r['breakdown'][k])}'></i></div><b>{r['breakdown'][k]}</b></div>"
            for k, label in LABELS if k in r["breakdown"]
        )
        reasoning = html.escape(r["reasoning"].split("–", 1)[-1].strip())
        tags = html.escape(" ".join(r["hashtags"]))
        cards.append(f"""
<div class='vc-card'>
  <video src='{_file_url(r["file"])}' controls preload='metadata' playsinline></video>
  <div class='vc-body'>
    <div class='vc-top'>
      <div class='vc-badge' style='background:{_color(v)}'><div>{v}<small>VIRALITY</small></div></div>
      <div><p class='vc-title'>{html.escape(r["title"])}</p>
      <div class='vc-meta'><a href='{html.escape(r["source_link"])}' target='_blank'>{fmt_time(r["start"])}</a>
        · {r["end"] - r["start"]:.0f}s · {r["layout"]}</div></div>
    </div>
    <p class='vc-reason'>Score: {v}/100 – {reasoning}</p>
    {f"<p class='vc-why'>AI: {html.escape(r['reason'])}</p>" if r["reason"] else ""}
    {bars}
    <div class='vc-tags'>{tags}</div>
    {_thumb_strip(r)}
  </div>
</div>""")
    out = CSS + "<div class='vc-grid'>" + "".join(cards) + "</div>"
    if runners:
        rows = "".join(
            f"<tr><td><span class='vc-pill' style='background:{_color(r['virality'])}'>{r['virality']}</span></td>"
            f"<td><a href='{html.escape(r['source_link'])}' target='_blank'>{fmt_time(r['start'])}</a> "
            f"({r['end'] - r['start']:.0f}s)</td><td><b>{html.escape(r['title'])}</b><br>"
            f"{html.escape(r['reasoning'].split('–', 1)[-1].strip())}</td></tr>"
            for r in runners
        )
        out += (f"<h3 style='margin:22px 0 4px'>Runners-up (scored, not rendered)</h3>"
                f"<table class='vc-runners'><tr><th>Score</th><th>Time</th><th>Why</th></tr>{rows}</table>")
    out += f"<p class='vc-meta' style='margin-top:14px'>Saved to <code>{html.escape(str(out_dir))}</code></p>"
    return out


def process(url, num_clips, min_len, max_len, layout, captions, hook, whisper_model, llm_model, brand_safe, thumbnails):
    if not url.strip():
        yield "Paste a YouTube link first.", "", None
        return
    if min_len >= max_len:
        yield "Minimum length must be shorter than maximum length.", "", None
        return

    lines, box = [], {}

    def log(msg):
        lines.append(str(msg))

    def work():
        try:
            box["result"] = run(url, int(num_clips), min_len, max_len, layout, captions, hook,
                                whisper_model, llm_model.strip() or "qwen3:8b", brand_safe,
                                thumbnails, log=log)
        except Exception as e:
            log(f"ERROR: {e}")
            traceback.print_exc()

    t = threading.Thread(target=work, daemon=True)
    t.start()
    while t.is_alive():
        time.sleep(0.7)
        yield "\n".join(lines[-40:]), "", None

    if "result" not in box:
        yield "\n".join(lines[-40:]), "", None
        return
    results, runners, out_dir = box["result"]
    files = [r["file"] for r in results] + [str(out_dir / "post_captions.txt")]
    files += [p for r in results for p in (r.get("thumbnails") or {}).get("covers", [])]
    files += [r["thumbnails"]["youtube"] for r in results if (r.get("thumbnails") or {}).get("youtube")]
    yield "\n".join(lines[-40:]), render_cards(results, runners, out_dir), files


with gr.Blocks(title="Hookshot") as demo:
    gr.Markdown("# Hookshot\nPaste a YouTube link. Every 15-60s segment is scored on **hook strength**, "
                "**emotion**, **keyword density** and **dead air**, then a local AI judges the best ones. "
                "Everything runs on your PC for free. Approve clips in **Post queue** to publish them on a schedule.")
    with gr.Tab("Make clips"):
        with gr.Row():
            url = gr.Textbox(label="YouTube link (or local video path)", placeholder="https://www.youtube.com/watch?v=...", scale=4)
            go = gr.Button("Find clips", variant="primary", scale=1)
        with gr.Accordion("Settings", open=False):
            with gr.Row():
                num_clips = gr.Slider(1, 15, value=5, step=1, label="Number of clips")
                min_len = gr.Slider(5, 90, value=15, step=1, label="Min length (s)")
                max_len = gr.Slider(10, 180, value=60, step=1, label="Max length (s)")
            with gr.Row():
                layout = gr.Dropdown(["auto", "track", "stack", "fit"], value="auto", label="Layout",
                                     info="auto picks: track = follow face, stack = facecam over gameplay, fit = full frame + blur")
                captions = gr.Checkbox(value=True, label="Word-by-word captions")
                hook = gr.Checkbox(value=True, label="Hook title at start")
                brand_safe = gr.Checkbox(value=True, label="Brand-safe scoring",
                                         info="Lower scores for slurs / explicit content that platforms limit")
                thumbnails = gr.Checkbox(value=True, label="Thumbnails",
                                         info="3 vertical covers + a YouTube thumbnail per clip")
            with gr.Row():
                whisper_model = gr.Dropdown(["large-v3-turbo", "large-v3", "medium"], value="large-v3-turbo",
                                            label="Speech model", info="large-v3 = most accurate, about 3x slower")
                llm_model = gr.Textbox(value="qwen3:8b", label="Ollama model for judging clips")
        log_box = gr.Textbox(label="Progress", lines=10, max_lines=10, autoscroll=True)
        preview = gr.HTML()
        files = gr.File(label="Download", file_count="multiple")

        go.click(process, [url, num_clips, min_len, max_len, layout, captions, hook, whisper_model, llm_model, brand_safe, thumbnails],
                 [log_box, preview, files])

    with gr.Tab("Post queue"):
        post_queue.build()

if __name__ == "__main__":
    JOBS_DIR.mkdir(exist_ok=True)
    post_worker.start()  # uploads approved clips in the background
    demo.queue().launch(inbrowser="--no-browser" not in sys.argv, allowed_paths=[str(JOBS_DIR)])
