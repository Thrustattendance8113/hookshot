# Privacy Policy

**Effective date:** October 17, 2026

Hookshot is free, open-source software that runs entirely on your own computer. This policy explains what happens to your data when you use it. The short version: **we don't collect anything.**

## 1. Who we are
Hookshot is an open-source project published at [github.com/jaxstudio1/hookshot](https://github.com/jaxstudio1/hookshot) ("Hookshot", "we", "us"). There is no Hookshot account, server, website backend or cloud service. The software runs only on the device where you install it.

## 2. Information we collect
**None.** Hookshot does not collect, store, sell, share or transmit any personal information to us or to anyone else. In particular:
- No accounts, sign-ups or email addresses
- No analytics, telemetry, crash reporting or usage tracking. Hookshot also switches off the optional analytics of the libraries it uses (Gradio usage analytics and Hugging Face Hub telemetry)
- No cookies or trackers. The web page you see is served by your own computer at `http://127.0.0.1` and is not exposed to the internet
- No uploads. Your videos, transcripts, clips and settings are never sent to us

## 3. Data that stays on your computer
To do its job, Hookshot creates these files locally, in the folder where you installed it:

| Data | Where | Purpose |
|---|---|---|
| Downloaded videos or audio, plus video metadata (title, channel name, replay graph) | `jobs/<video id>/` | Analyzing and cutting clips |
| Transcripts and loudness data | `jobs/<video id>/` | Scoring moments, burning in captions |
| Rendered clips, thumbnails, `clips.json`, `post_captions.txt` | `jobs/<video id>/clips_*/` | Your output |
| AI and face-detection models | `models/`, your Hugging Face cache, Ollama's model folder | Running the analysis locally |

Transcription (Whisper), face detection, person cutouts and the AI judge (via Ollama) all run **on your own hardware**. Hookshot talks to Ollama only through `localhost`.

**Deleting your data:** delete the `jobs/` folder (or the whole Hookshot folder). Nothing is kept anywhere else by Hookshot.

## 4. Third-party connections
Hookshot connects to the internet only to fetch what you ask for and the open-source components it needs. When it does, your computer talks directly to these services, under **their** privacy policies. Like any website, they can see your IP address and the request.

| When | Service | Why |
|---|---|---|
| Every time you paste a link | **YouTube / Google** (or another site you link), via [yt-dlp](https://github.com/yt-dlp/yt-dlp) | Downloading the video, its metadata and its "Most replayed" data |
| Setup / first run | **Microsoft winget** and the package sources it uses | Installing FFmpeg, uv, Ollama and Deno |
| Setup / first run | **PyPI** and **GitHub** (via uv) | Downloading Python and Python packages |
| Setup / first run | **Hugging Face** | Downloading the Whisper speech model |
| Setup / first run | **Ollama's model library** (through the Ollama app) | Downloading the Qwen3 AI model |
| Setup / first run | **GitHub** | Downloading the face-detection (YuNet) and person-segmentation (U2-Net) models |

Hookshot sends these services only what's needed to make the download (for example, the video URL you pasted). It never sends your transcripts, clips or files.

The tools Hookshot installs, such as Ollama, are separate applications with their own privacy practices (for example, update checks). Please review their policies:
[YouTube / Google](https://policies.google.com/privacy) · [Ollama](https://ollama.com/privacy) · [Hugging Face](https://huggingface.co/privacy) · [GitHub](https://docs.github.com/site-policy/privacy-policies/github-general-privacy-statement) · [Microsoft](https://privacy.microsoft.com/privacystatement)

## 5. Content you process
Videos you download may contain other people's faces, voices and personal information. That content stays on your computer, but **you** decide what to do with it and are responsible for handling it lawfully. That includes respecting creators' rights and the privacy of people who appear in it. See the [Terms of Service](TERMS_OF_SERVICE.md).

## 6. Children
Hookshot doesn't knowingly collect data from anyone, including children under 13 (or the minimum age in your country), because it doesn't collect data at all.

## 7. GitHub
If you open an issue, start a discussion or contribute on GitHub, that happens on GitHub's platform under [GitHub's Privacy Statement](https://docs.github.com/site-policy/privacy-policies/github-general-privacy-statement). Whatever you post there is public.

## 8. Changes to this policy
If a future version of Hookshot changes how data is handled, this file will be updated in the repository and the effective date above will change. The version in the repository is the current one.

## 9. Contact
Questions about this policy: open an issue at [github.com/jaxstudio1/hookshot/issues](https://github.com/jaxstudio1/hookshot/issues).
