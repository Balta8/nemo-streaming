"""Settings shared by every test module (read before speech_service.config is first imported)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TTS_PROVIDERS_FILE", str(ROOT / "config" / "tts.dummy.json"))
os.environ.setdefault("TTS_MAX_CHARS", "300")
os.environ.setdefault("TTS_STREAM_IDLE_S", "2")
