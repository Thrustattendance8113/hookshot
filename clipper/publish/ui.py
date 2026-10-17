"""The "Post queue" tab of the Hookshot page."""
import html
import time
from datetime import datetime

import gradio as gr

from . import store, tiktok, worker, youtube
from .schedule import parse_times

PLATFORMS = [("YouTube Shorts", "youtube"), ("TikTok", "tiktok")]
PAGE = 10  # video players per page; dozens at once make the page sluggish
VIEWS = ["To review", "Scheduled", "Posted", "Skipped / failed"]
VIEW_STATUS = {"To review": {"review"}, "Scheduled": {"approved"}, "Posted": {"done"}, "Skipped / failed": {"skipped", "failed"}}
CATEGORIES = [("Entertainment", "24"), ("Gaming", "20"), ("People & Blogs", "22"), ("Comedy", "23"), ("Sports", "17")]
PRIVACY = [("Public at the scheduled time", "scheduled"), ("Unlisted (testing)", "unlisted"), ("Private", "private")]

_channel = {"name": None}


def _accounts_md() -> str:
    if youtube.is_connected():
        if _channel["name"] is None:
            _channel["name"] = youtube.channel_name() or "connected"
        yt = f"✅ **YouTube:** {html.escape(_channel['name'])}"
    elif youtube.CLIENT_FILE.exists():
        yt = "⚠️ **YouTube:** client loaded, click *Connect YouTube*"
    else:
        yt = "❌ **YouTube:** not set up"
    if tiktok.is_connected():
        tk = "✅ **TikTok:** connected"
    elif tiktok.is_configured():
        tk = "⚠️ **TikTok:** app saved, click *Connect TikTok*"
    else:
        tk = "➖ **TikTok:** not set up (optional)"
    counts = {v: sum(1 for i in store.items() if i["status"] in VIEW_STATUS[v]) for v in VIEWS}
    return f"{yt} &nbsp;·&nbsp; {tk} &nbsp;·&nbsp; " + " · ".join(f"{v}: **{n}**" for v, n in counts.items())


def _when(iso: str | None) -> str:
    if not iso:
        return ""
    d = datetime.fromisoformat(iso)
    return d.strftime("%a %b %d, %I:%M %p").replace(" 0", " ")


def _status_line(item: dict) -> str:
    parts = []
    if item.get("slot") and item["status"] in ("approved", "done"):
        parts.append(f"🕒 **{_when(item['slot'])}**")
    yt = item.get("youtube") or {}
    if "youtube" in item["platforms"]:
        if yt.get("url"):
            parts.append(f"YouTube: {yt.get('state', 'uploaded')} · [open]({yt['url']})")
        elif yt.get("error"):
            parts.append(f"YouTube: ⚠️ {html.escape(yt['error'][:120])}" + (" (gave up)" if yt.get("final_error") else " (will retry)"))
        elif item["status"] == "approved":
            parts.append("YouTube: uploading…" if youtube.is_connected() else "YouTube: waiting for you to connect")
    tk = item.get("tiktok") or {}
    if "tiktok" in item["platforms"]:
        if tk.get("url"):
            parts.append(f"TikTok: posted · [open]({tk['url']})")
        elif tk.get("error"):
            parts.append(f"TikTok: ⚠️ {html.escape(str(tk['error'])[:120])}")
        elif tk.get("state"):
            parts.append(f"TikTok: {tk['state'].replace('_', ' ').lower()}")
        elif item["status"] == "approved":
            parts.append("TikTok: posts at the slot time (keep Hookshot running)" if tiktok.is_connected()
                         else "TikTok: waiting for you to connect")
    return " &nbsp;·&nbsp; ".join(parts)


def _signature() -> str:
    return "|".join(f"{i['id']}:{i['status']}:{(i.get('youtube') or {}).get('state')}:{(i.get('tiktok') or {}).get('state')}"
                    f":{(i.get('youtube') or {}).get('error')}" for i in store.items())


def build(log=print) -> None:
    version = gr.State(0)
    accounts = gr.Markdown(_accounts_md())

    with gr.Accordion("Accounts & schedule", open=not youtube.is_connected()):
        with gr.Tab("YouTube"):
            gr.Markdown(
                "1. In [Google Cloud Console](https://console.cloud.google.com/apis/credentials) enable **YouTube Data API v3**, "
                "set the OAuth app to **In production** (Google Auth Platform → Audience → Publish app), and create an "
                "OAuth client of type **Desktop app**. Download its JSON.\n"
                "2. Load the JSON here, then click **Connect YouTube** and sign in with the channel's Google account. "
                "Google will warn that the app isn't verified: choose *Advanced → Go to …* (it's your own app).")
            client = gr.File(label="Google OAuth client JSON", file_types=[".json"], type="filepath")
            with gr.Row():
                yt_connect = gr.Button("Connect YouTube", variant="primary")
                yt_disconnect = gr.Button("Disconnect")
            yt_msg = gr.Markdown()
        with gr.Tab("TikTok"):
            port = store.settings()["tiktok_redirect_port"]
            gr.Markdown(
                "1. Create an app at [TikTok for Developers](https://developers.tiktok.com/apps) and add **Login Kit** "
                f"(Desktop) and **Content Posting API** with the `video.publish` scope. Redirect URI: `http://localhost:{port}/callback/`\n"
                "2. Paste the app's client key and secret, save, then **Connect TikTok**.\n\n"
                "Until TikTok audits your app, posts are **private (only you can see them)** and your TikTok account must be "
                "set to private. TikTok's API can't schedule, so Hookshot has to be running at the slot time to post there.")
            with gr.Row():
                tk_key = gr.Textbox(label="Client key", value=store.settings().get("tiktok_client_key", ""))
                tk_secret = gr.Textbox(label="Client secret", type="password",
                                       placeholder="saved" if tiktok.SECRET_FILE.exists() else "")
            with gr.Row():
                tk_save = gr.Button("Save app")
                tk_connect = gr.Button("Connect TikTok", variant="primary")
                tk_disconnect = gr.Button("Disconnect")
            tk_msg = gr.Markdown()
        with gr.Tab("Schedule"):
            s = store.settings()
            with gr.Row():
                times = gr.Textbox(label="Daily posting times (your time zone)", value=", ".join(s["times"]),
                                   info="One clip per slot, e.g. 9:00, 13:00, 19:00 or 9am, 1pm, 7pm")
                privacy = gr.Dropdown(PRIVACY, value=s["youtube_privacy"], label="YouTube visibility")
                category = gr.Dropdown(CATEGORIES, value=s["youtube_category"], label="YouTube category")
                defaults = gr.CheckboxGroup(PLATFORMS, value=s["default_platforms"], label="Default platforms for new clips")
            sched_save = gr.Button("Save schedule")
            sched_msg = gr.Markdown()

    with gr.Row():
        view = gr.Radio(VIEWS, value="To review", label="Show", scale=4)
        import_btn = gr.Button("Import clips from earlier runs", scale=1)
        refresh = gr.Button("Refresh", scale=0)
    msg = gr.Markdown()
    limit = gr.State(PAGE)

    @gr.render(inputs=[version, view, limit])
    def show(_v, which, shown):
        rows = [i for i in store.items() if i["status"] in VIEW_STATUS[which]]
        rows.sort(key=lambda i: i.get("slot") or "") if which == "Scheduled" else rows.sort(key=lambda i: -(i.get("virality") or 0))
        if not rows:
            gr.Markdown("*Nothing here yet.*" + (" Rendered clips show up here automatically, or use *Import clips from earlier runs*."
                                                  if which == "To review" else ""))
            return
        for item in rows[:shown]:
            iid = item["id"]
            with gr.Group():
                with gr.Row(equal_height=False):
                    gr.Video(item["file"], height=360, scale=1, show_label=False, interactive=False)
                    with gr.Column(scale=3):
                        score = item.get("virality")
                        gr.Markdown((f"**Virality {score}/100** – " if score is not None else "")
                                    + html.escape((item.get("reasoning") or "").split("–", 1)[-1].strip())
                                    + (f" · [source]({item['source_link']})" if item.get("source_link") else ""))
                        line = _status_line(item)
                        if line:
                            gr.Markdown(line)
                        editable = item["status"] == "review"
                        title = gr.Textbox(item["title"], label="Title", max_lines=1, interactive=editable)
                        desc = gr.Textbox(item["description"], label="Description / caption", lines=4, interactive=editable)
                        plats = gr.CheckboxGroup(PLATFORMS, value=item["platforms"], label="Post to", interactive=editable)
                        with gr.Row():
                            if item["status"] == "review":
                                b_ok = gr.Button("Approve → next slot", variant="primary")
                                b_now = gr.Button("Post now")
                                b_skip = gr.Button("Skip")
                                b_ok.click(lambda t, d, p, i=iid: _approve(i, t, d, p, "next"), [title, desc, plats], [version, msg, accounts])
                                b_now.click(lambda t, d, p, i=iid: _approve(i, t, d, p, "now"), [title, desc, plats], [version, msg, accounts])
                                b_skip.click(lambda i=iid: _do(worker.skip, i, "Skipped."), None, [version, msg, accounts])
                            elif item["status"] == "approved":
                                gr.Button("Back to review").click(
                                    lambda i=iid: _do(worker.unapprove, i, "Moved back to review."), None, [version, msg, accounts])
                            elif item["status"] in ("skipped", "failed"):
                                gr.Button("Restore to review").click(
                                    lambda i=iid: _do(lambda x: store.update(x, status="review", slot=None), i, "Restored."),
                                    None, [version, msg, accounts])
                                gr.Button("Remove from queue").click(
                                    lambda i=iid: _do(store.remove, i, "Removed (the video file is kept)."), None, [version, msg, accounts])

        if len(rows) > shown:
            gr.Button(f"Show more ({len(rows) - shown} left)").click(lambda n: n + PAGE, limit, limit)

    def bump(text=""):
        return time.time(), text, _accounts_md()

    def _approve(i, t, d, p, when):
        if not p:
            return gr.skip(), "Pick at least one platform.", gr.skip()
        if "youtube" in p and not youtube.is_connected():
            note = " YouTube isn't connected yet; it will upload as soon as you connect."
        else:
            note = ""
        try:
            item = worker.approve(i, t, d, p, when)
        except Exception as e:
            return gr.skip(), f"⚠️ {e}", gr.skip()
        return time.time(), f"Approved: goes live **{_when(item['slot'])}**.{note}", _accounts_md()

    def _do(fn, i, text):
        try:
            fn(i)
            return bump(text)
        except Exception as e:
            return gr.skip(), f"⚠️ {e}", gr.skip()

    def on_import():
        try:
            n = store.import_past_runs()
        except Exception as e:
            return gr.skip(), f"⚠️ Import failed: {e}", gr.skip()
        return time.time(), f"Imported {n} clip{'s' if n != 1 else ''}.", _accounts_md()

    def on_client(path):
        if not path:
            return gr.skip(), gr.skip()
        try:
            return youtube.save_client_file(path), _accounts_md()
        except Exception as e:
            return f"⚠️ {e}", _accounts_md()

    def on_yt_connect():
        try:
            name = youtube.connect()
            _channel["name"] = name
            worker.kick()
            return f"Connected to **{html.escape(name)}**.", _accounts_md()
        except Exception as e:
            return f"⚠️ {e}", _accounts_md()

    def on_yt_disconnect():
        youtube.disconnect()
        _channel["name"] = None
        return "Disconnected.", _accounts_md()

    def on_tk_save(key, secret):
        tiktok.save_app(key, secret)
        return "Saved." if tiktok.is_configured() else "Saved the key; enter the secret too.", _accounts_md()

    def on_tk_connect():
        try:
            user = tiktok.connect()
            worker.kick()
            return f"Connected to TikTok as **{html.escape(user)}**.", _accounts_md()
        except Exception as e:
            return f"⚠️ {e}", _accounts_md()

    def on_tk_disconnect():
        tiktok.disconnect()
        return "Disconnected.", _accounts_md()

    def on_sched(t, p, c, d):
        try:
            hm = parse_times(t)
        except ValueError as e:
            return f"⚠️ {e}"
        store.save_settings(times=[f"{h:02d}:{m:02d}" for h, m in hm], youtube_privacy=p, youtube_category=c,
                            default_platforms=d or ["youtube"])
        return f"Saved: {', '.join(datetime(2000, 1, 1, h, m).strftime('%I:%M %p').lstrip('0') for h, m in hm)}."

    def on_timer(last):
        sig = _signature()
        if sig == last:
            return gr.skip(), gr.skip(), gr.skip()
        return sig, time.time(), _accounts_md()

    client.upload(on_client, client, [yt_msg, accounts])
    yt_connect.click(on_yt_connect, None, [yt_msg, accounts])
    yt_disconnect.click(on_yt_disconnect, None, [yt_msg, accounts])
    tk_save.click(on_tk_save, [tk_key, tk_secret], [tk_msg, accounts])
    tk_connect.click(on_tk_connect, None, [tk_msg, accounts])
    tk_disconnect.click(on_tk_disconnect, None, [tk_msg, accounts])
    sched_save.click(on_sched, [times, privacy, category, defaults], sched_msg)
    import_btn.click(on_import, None, [version, msg, accounts])
    view.change(lambda: PAGE, None, limit)
    refresh.click(lambda: (time.time(), _accounts_md()), None, [version, accounts])

    # re-render only when the worker changed something, so typing in a title isn't wiped every few seconds
    sig = gr.State(_signature())
    gr.Timer(15).tick(on_timer, sig, [sig, version, accounts])
