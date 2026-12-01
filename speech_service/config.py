"""All settings come from environment variables (or a .env file). See .env.example for the full list.

Values are read and checked once, at import; a bad value stops the server at start-up with a clear
message instead of failing on the first request.
"""

import os
from dataclasses import dataclass, field
from typing import List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:          # python-dotenv is optional; plain environment variables still work
    pass


def _int(name, default, lo=None, hi=None):
    raw = os.getenv(name, str(default))
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{name}={v} must be between {lo} and {hi}")
    return v


def _float(name, default, lo=None, hi=None):
    raw = os.getenv(name, str(default))
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{name}={v} must be between {lo} and {hi}")
    return v


def _bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _list(name, default=""):
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    # ── models ──
    providers_file: str = os.getenv("STT_PROVIDERS_FILE", "")
    # Used when no providers file is given: one Nemotron provider with this model URI
    model_uri: str = os.getenv("STT_MODEL", "nvidia/nemotron-3.5-asr-streaming-0.6b")
    model_title: str = os.getenv("STT_MODEL_TITLE", "Arabic")
    hide_internals: bool = _bool("STT_HIDE_INTERNALS", True)
    device: str = os.getenv("STT_DEVICE", "cuda")
    att_context: str = os.getenv("STT_ATT_CONTEXT", "56,3")          # chunk = (right + 1) x 80 ms
    language: str = os.getenv("STT_LANGUAGE", "auto")                # "auto" keeps English in Latin letters
    amp: str = os.getenv("STT_AMP", "bf16")                          # bf16 | fp16 | none
    max_batch: int = _int("STT_MAX_BATCH", 64, 1, 512)
    endpoint_silence_ms: int = _int("STT_ENDPOINT_SILENCE_MS", 500, 100, 5000)
    model_cache: str = os.getenv("STT_MODEL_CACHE", "")
    modal_mounts: str = os.getenv("STT_MODAL_MOUNTS", "")

    # ── limits (input validation) ──
    max_upload_mb: float = _float("STT_MAX_UPLOAD_MB", 200, 1, 2000)
    max_file_minutes: float = _float("STT_MAX_FILE_MINUTES", 120, 0.1, 1440)
    max_streams: int = _int("STT_MAX_STREAMS", 64, 1, 10000)
    max_stream_minutes: float = _float("STT_MAX_STREAM_MINUTES", 60, 0.1, 1440)
    max_frame_kb: int = _int("STT_MAX_FRAME_KB", 256, 1, 10240)      # one WebSocket audio message
    stream_idle_s: float = _float("STT_STREAM_IDLE_S", 30, 1, 3600)  # no audio for this long -> close
    min_rate: int = 8000
    max_rate: int = 96000

    # ── file transcription ──
    file_split: str = os.getenv("STT_FILE_SPLIT", "vad")             # vad | fixed (fixed needs no torch)

    # ── text-to-speech ──
    # A JSON file listing the TTS models and their voices (see config/tts.example.json). Empty = TTS is off.
    tts_providers_file: str = os.getenv("TTS_PROVIDERS_FILE", "")
    tts_max_chars: int = _int("TTS_MAX_CHARS", 2000, 1, 20000)
    tts_max_streams: int = _int("TTS_MAX_STREAMS", 32, 1, 10000)
    tts_stream_idle_s: float = _float("TTS_STREAM_IDLE_S", 120, 1, 3600)
    tts_min_speed: float = _float("TTS_MIN_SPEED", 0.7, 0.3, 1.0)
    tts_max_speed: float = _float("TTS_MAX_SPEED", 1.3, 1.0, 3.0)
    tts_max_steps: int = _int("TTS_MAX_STEPS", 32, 1, 128)
    tts_max_first_words: int = _int("TTS_MAX_FIRST_WORDS", 8, 0, 64)

    # ── security / web ──
    api_keys: List[str] = field(default_factory=lambda: _list("STT_API_KEYS"))
    cors_origins: List[str] = field(default_factory=lambda: _list("STT_CORS_ORIGINS", "*"))
    log_level: str = os.getenv("STT_LOG_LEVEL", "INFO").upper()

    def __post_init__(self):
        if self.file_split not in ("vad", "fixed"):
            raise ValueError("STT_FILE_SPLIT must be 'vad' or 'fixed'")
        if self.amp not in ("bf16", "fp16", "none"):
            raise ValueError("STT_AMP must be bf16, fp16 or none")
        try:
            left, right = (int(x) for x in self.att_context.split(","))
        except Exception:
            raise ValueError("STT_ATT_CONTEXT must look like '56,3'")
        if left < 0 or right < 0:
            raise ValueError("STT_ATT_CONTEXT values must be >= 0")
        if self.providers_file and not os.path.exists(self.providers_file):
            raise ValueError(f"STT_PROVIDERS_FILE={self.providers_file} does not exist")
        if self.tts_providers_file and not os.path.exists(self.tts_providers_file):
            raise ValueError(f"TTS_PROVIDERS_FILE={self.tts_providers_file} does not exist")


settings = Settings()
if settings.model_cache:
    os.environ.setdefault("STT_MODEL_CACHE", settings.model_cache)
if settings.modal_mounts:
    os.environ.setdefault("STT_MODAL_MOUNTS", settings.modal_mounts)
