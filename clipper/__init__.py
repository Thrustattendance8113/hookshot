"""Hookshot: turn a long video or stream into vertical short-form clips, fully local."""
import os

# no telemetry from the libraries we use (see PRIVACY_POLICY.md)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("DO_NOT_TRACK", "1")
