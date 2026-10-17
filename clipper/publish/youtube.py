"""YouTube Shorts uploads with the YouTube Data API v3.

Sign-in uses an OAuth "Desktop app" client (secrets/google_client_secret.json); the token is saved to
secrets/youtube_token.json. Scheduled posts are uploaded as private with status.publishAt, so YouTube
itself makes them public at the slot time even if this PC is off.
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .store import SECRETS_DIR

CLIENT_FILE = SECRETS_DIR / "google_client_secret.json"
TOKEN_FILE = SECRETS_DIR / "youtube_token.json"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly"]


def save_client_file(path: str) -> str:
    """Validate and store a downloaded OAuth client JSON. Returns a short description."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    kind = "installed" if "installed" in data else "web" if "web" in data else None
    if kind is None:
        raise ValueError("That isn't an OAuth client file (expected an 'installed' or 'web' section).")
    SECRETS_DIR.mkdir(exist_ok=True)
    shutil.copyfile(path, CLIENT_FILE)
    TOKEN_FILE.unlink(missing_ok=True)  # a new client needs a fresh sign-in
    if kind == "web":
        return ("Saved, but this is a Web client: add http://localhost:8080/ as an authorized redirect URI in "
                "Google Cloud Console, or create a Desktop app client instead.")
    return "Saved Desktop client. Now click Connect YouTube."


def _credentials():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    if not TOKEN_FILE.exists():
        return None
    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return creds if creds and creds.valid else None


def connect() -> str:
    """Open the browser for Google sign-in and store the token. Returns the channel name."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    if not CLIENT_FILE.exists():
        raise RuntimeError("Load your Google OAuth client JSON first.")
    web = "web" in json.loads(CLIENT_FILE.read_text(encoding="utf-8"))
    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_FILE), SCOPES)
    # Desktop clients accept any localhost port; Web clients only the registered redirect URI
    creds = flow.run_local_server(port=8080 if web else 0, open_browser=True, prompt="consent",
                                  authorization_prompt_message="", success_message=
                                  "Hookshot is connected to YouTube. You can close this tab.")
    SECRETS_DIR.mkdir(exist_ok=True)
    TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return channel_name() or "your channel"


def disconnect() -> None:
    TOKEN_FILE.unlink(missing_ok=True)


def _service():
    from googleapiclient.discovery import build
    creds = _credentials()
    if creds is None:
        raise RuntimeError("YouTube isn't connected.")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def channel_name() -> str | None:
    try:
        res = _service().channels().list(part="snippet", mine=True).execute()
        items = res.get("items") or []
        return items[0]["snippet"]["title"] if items else None
    except Exception:
        return None


def is_connected() -> bool:
    try:
        return _credentials() is not None
    except Exception:
        return False


def upload(item: dict, privacy: str, publish_at: datetime | None, category: str = "24", log=print) -> dict:
    """Upload item's video. privacy: scheduled | public | unlisted | private. Returns {id, url, state}."""
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
    status = {"selfDeclaredMadeForKids": False, "containsSyntheticMedia": False}
    if privacy == "scheduled" and publish_at:
        status.update(privacyStatus="private",
                      publishAt=publish_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    else:
        status["privacyStatus"] = "public" if privacy == "scheduled" else privacy
    body = {
        "snippet": {"title": item["title"][:100], "description": item["description"][:5000],
                    "tags": item.get("tags", [])[:15], "categoryId": str(category)},
        "status": status,
    }
    media = MediaFileUpload(item["file"], mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    request = _service().videos().insert(part="snippet,status", body=body, media_body=media)
    response, retries = None, 0
    while response is None:
        try:
            _, response = request.next_chunk()
        except HttpError as e:
            if e.resp.status in (500, 502, 503, 504) and retries < 5:
                retries += 1
                continue
            raise
    vid = response["id"]
    state = "scheduled" if "publishAt" in status else status["privacyStatus"]
    return {"id": vid, "url": f"https://youtube.com/shorts/{vid}", "state": state}


def set_schedule(video_id: str, publish_at: datetime | None) -> str:
    """Re-time an uploaded video. publish_at=None keeps it private with no publish time (unscheduled)."""
    status = {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": False}
    if publish_at:
        status["publishAt"] = publish_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _service().videos().update(part="status", body={"id": video_id, "status": status}).execute()
    return "scheduled" if publish_at else "unscheduled"
