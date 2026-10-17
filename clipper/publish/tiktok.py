"""TikTok direct posting with the Content Posting API.

Needs a TikTok for Developers app with Login Kit (Desktop) + Content Posting API and the video.publish scope.
Register this redirect URI on the app:  http://localhost:<port>/callback/   (default port 8765)
Until TikTok audits the app, posts can only be SELF_ONLY (private) and only to a private account.

The API can't schedule, so the queue worker posts at the slot time while Hookshot is running.
"""
import hashlib
import http.server
import json
import secrets as pysecrets
import time
import urllib.parse
import webbrowser
from pathlib import Path

import requests

from . import store

AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
API = "https://open.tiktokapis.com/v2/post/publish"
SECRET_FILE = store.SECRETS_DIR / "tiktok_client_secret.txt"
TOKEN_FILE = store.SECRETS_DIR / "tiktok_token.json"
SCOPES = "user.info.basic,video.publish"


def save_app(client_key: str, client_secret: str) -> None:
    store.save_settings(tiktok_client_key=client_key.strip())
    store.SECRETS_DIR.mkdir(exist_ok=True)
    if client_secret.strip():
        SECRET_FILE.write_text(client_secret.strip(), encoding="utf-8")


def _app() -> tuple[str, str, int]:
    s = store.settings()
    key = s.get("tiktok_client_key", "")
    secret = SECRET_FILE.read_text(encoding="utf-8").strip() if SECRET_FILE.exists() else ""
    if not key or not secret:
        raise RuntimeError("Enter your TikTok app's client key and secret first.")
    return key, secret, int(s.get("tiktok_redirect_port", 8765))


def is_configured() -> bool:
    try:
        _app()
        return True
    except RuntimeError:
        return False


def is_connected() -> bool:
    return TOKEN_FILE.exists()


def connect(timeout: float = 300) -> str:
    """Desktop OAuth with PKCE via a one-shot localhost callback. Returns the TikTok username."""
    key, secret, port = _app()
    redirect = f"http://localhost:{port}/callback/"
    verifier = pysecrets.token_urlsafe(64)[:96]
    challenge = hashlib.sha256(verifier.encode()).hexdigest()  # TikTok desktop wants hex, not base64url
    state = pysecrets.token_urlsafe(16)
    result: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            result.update({k: v[0] for k, v in q.items()})
            ok = "code" in result and result.get("state") == state
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(("<h2>Hookshot is connected to TikTok. You can close this tab.</h2>" if ok else
                              f"<h2>TikTok sign-in failed: {result.get('error_description', 'unknown error')}</h2>"
                              ).encode())

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", port), Handler)
    server.timeout = 1
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "client_key": key, "scope": SCOPES, "redirect_uri": redirect, "state": state, "response_type": "code",
        "code_challenge": challenge, "code_challenge_method": "S256"})
    webbrowser.open(url)
    deadline = time.time() + timeout
    while not result and time.time() < deadline:
        server.handle_request()
    server.server_close()
    if result.get("state") != state or "code" not in result:
        raise RuntimeError(f"TikTok sign-in failed: {result.get('error_description') or result.get('error') or 'timed out'}")
    tok = requests.post(TOKEN_URL, data={
        "client_key": key, "client_secret": secret, "code": result["code"], "grant_type": "authorization_code",
        "redirect_uri": redirect, "code_verifier": verifier}, timeout=30).json()
    _save_token(tok)
    return creator_info().get("creator_username", "your account")


def disconnect() -> None:
    TOKEN_FILE.unlink(missing_ok=True)


def _save_token(tok: dict) -> None:
    if "access_token" not in tok:
        raise RuntimeError(f"TikTok token error: {tok.get('error_description') or tok}")
    tok["expires_at"] = time.time() + int(tok.get("expires_in", 86400)) - 120
    store.SECRETS_DIR.mkdir(exist_ok=True)
    TOKEN_FILE.write_text(json.dumps(tok), encoding="utf-8")


def _token() -> str:
    if not TOKEN_FILE.exists():
        raise RuntimeError("TikTok isn't connected.")
    tok = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
    if time.time() >= tok.get("expires_at", 0):
        key, secret, _ = _app()
        new = requests.post(TOKEN_URL, data={"client_key": key, "client_secret": secret,
                                             "grant_type": "refresh_token", "refresh_token": tok["refresh_token"]},
                            timeout=30).json()
        _save_token(new)  # TikTok may rotate the refresh token; always keep the newest
        tok = new
    return tok["access_token"]


def _post(path: str, body: dict | None = None) -> dict:
    r = requests.post(f"{API}/{path}", json=body or {}, timeout=60,
                      headers={"Authorization": f"Bearer {_token()}", "Content-Type": "application/json; charset=UTF-8"})
    data = r.json()
    err = data.get("error", {})
    if err.get("code") not in (None, "ok"):
        raise RuntimeError(f"TikTok {path}: {err.get('code')} - {err.get('message')}")
    return data.get("data", {})


def creator_info() -> dict:
    return _post("creator_info/query/")


def _chunks(size: int) -> tuple[int, int]:
    """(chunk_size, total_chunk_count) per TikTok's rules: 5-64 MB chunks, count = floor, last chunk absorbs rest."""
    mb = 1024 * 1024
    if size <= 64 * mb:
        return size, 1
    chunk = 10 * mb
    return chunk, size // chunk


def post(item: dict, privacy: str = "SELF_ONLY") -> str:
    """Upload and direct-post item's video. Returns the publish_id to poll with status()."""
    info = creator_info()
    allowed = info.get("privacy_level_options") or []
    if privacy not in allowed:
        privacy = "SELF_ONLY" if "SELF_ONLY" in allowed else (allowed[0] if allowed else privacy)
    path = Path(item["file"])
    size = path.stat().st_size
    chunk, count = _chunks(size)
    caption = f"{item['title']}\n\n" + " ".join(f"#{t}" for t in item.get("tags", []))
    init = _post("video/init/", {
        "post_info": {"title": caption[:2200], "privacy_level": privacy,
                      "disable_duet": bool(info.get("duet_disabled")), "disable_stitch": bool(info.get("stitch_disabled")),
                      "disable_comment": bool(info.get("comment_disabled")), "video_cover_timestamp_ms": 1000},
        "source_info": {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk, "total_chunk_count": count},
    })
    with open(path, "rb") as f:
        for n in range(count):
            start = n * chunk
            end = size - 1 if n == count - 1 else start + chunk - 1
            f.seek(start)
            data = f.read(end - start + 1)
            r = requests.put(init["upload_url"], data=data, timeout=600, headers={
                "Content-Type": "video/mp4", "Content-Length": str(len(data)),
                "Content-Range": f"bytes {start}-{end}/{size}"})
            if r.status_code not in (200, 201, 206):
                raise RuntimeError(f"TikTok upload chunk {n + 1}/{count} failed: HTTP {r.status_code} {r.text[:200]}")
    return init["publish_id"]


def status(publish_id: str) -> dict:
    """{status: PROCESSING_UPLOAD | PUBLISH_COMPLETE | FAILED | ..., fail_reason, publicaly_available_post_id}"""
    return _post("status/fetch/", {"publish_id": publish_id})
