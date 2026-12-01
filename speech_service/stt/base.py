"""The contract every speech-to-text provider follows.

Adding a provider (our own model, Whisper, a cloud API ...) means one class
that subclasses STTProvider and implements:

    load()                         get the model ready (called once, may be slow)
    transcribe(audio, options)     one piece of audio (<= capabilities.max_chunk_s) -> text
    open_stream(send, rate, opts)  a live session; audio in, events out through `send`

Long files are NOT the provider's job: FileTranscriber (app/stt/files.py) cuts
them at pauses into pieces the provider can take and stitches the result,
with timestamps, the same way for every provider.

Stream events (dicts passed to `send`), the same for all providers:
    {"type": "speech_start"}                                      VAD: the speaker started talking
    {"type": "speech_end"}                                        VAD: the speaker went quiet
    {"type": "interim", "text": "...", "latency_ms": 120, "rtf": 0.04}  text so far, will change
    {"type": "final",   "text": "...", "start": 3.2, "end": 5.9}  sentence done, will not change
    {"type": "eos",     "eos_ms": 210}                            end of speech reached the screen
    {"type": "error",   "message": "..."}
"""

from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Dict, Optional

import numpy as np

from speech_service.stt.types import Capabilities, ProviderInfo

Send = Callable[[dict], Awaitable[None]]


class StreamSession(ABC):
    """One live connection."""

    @abstractmethod
    async def feed(self, pcm16: bytes) -> None:
        """Raw little-endian int16 mono PCM at the rate the session was opened with."""

    async def finish(self) -> None:
        """The client stopped sending: flush what is left as a final, if anything."""

    @abstractmethod
    async def close(self) -> None:
        """Release the session. Called once, always (also after errors)."""


class STTProvider(ABC):
    type: str = "base"                 # engine name, e.g. "nemotron"

    def __init__(self, id: str, model: str, title: str = "", description: str = "",
                 options: Optional[Dict[str, Any]] = None):
        self.id = id
        self.model = model             # model URI, see app/stt/loaders.py
        self.title = title or id
        self.description = description
        self.options = dict(options or {})
        self.loaded = False
        self.hide_internals = False    # set from config: show the title instead of engine/weights

    @property
    def public_model(self) -> str:
        """What clients see as the model: the title when internals are hidden, else the URI."""
        return self.title if self.hide_internals else self.model

    # ── required ──
    @property
    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    async def transcribe(self, audio: np.ndarray) -> str:
        """16 kHz mono float32, at most capabilities.max_chunk_s long. Returns plain text."""

    @abstractmethod
    def open_stream(self, send: Send, input_rate: int = 48000) -> StreamSession: ...

    # ── optional ──
    def details(self) -> Dict[str, Any]:
        """Extra facts for /v1/providers (device, context size ...)."""
        return {}

    def info(self, default: bool = False) -> ProviderInfo:
        hide = self.hide_internals
        return ProviderInfo(id=self.id, type="stt" if hide else self.type, model=self.public_model,
                            title=self.title, description=self.description, default=default,
                            loaded=self.loaded, capabilities=self.capabilities,
                            details=self.details() if self.loaded and not hide else {})
