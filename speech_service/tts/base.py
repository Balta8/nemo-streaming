"""The contract every text-to-speech provider follows.

Adding a TTS engine means one class that subclasses TTSProvider and implements:

    load()                                       get the model ready (called once, may be slow)
    voices()                                     the voices it can speak with
    synthesize(chunk, voice, speed, steps, seed) ONE chunk of text -> int16 PCM + timings

Chunking, validation, streaming and metrics are NOT the provider's job: tts/service.py does them the same way
for every provider, so a new engine gets streaming and per-chunk performance numbers for free.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from speech_service.tts.types import TTSCapabilities, TTSProviderInfo, VoiceInfo


@dataclass
class Synthesis:
    """One synthesised chunk."""
    pcm: np.ndarray            # int16 mono at capabilities.sample_rate
    queue_ms: float            # waited for the worker (another request was on the GPU)
    gen_ms: float              # text encoder + duration + flow matching
    vocoder_ms: float


class TTSProvider(ABC):
    type: str = "base"

    def __init__(self, id: str, model: str, title: str = "", description: str = "",
                 options: Optional[Dict[str, Any]] = None):
        self.id = id
        self.model = model
        self.title = title or id
        self.description = description
        self.options = dict(options or {})
        self.loaded = False
        self.hide_internals = False

    @property
    def public_model(self) -> str:
        return self.title if self.hide_internals else self.model

    # ── required ──
    @property
    @abstractmethod
    def capabilities(self) -> TTSCapabilities: ...

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def voices(self) -> List[VoiceInfo]: ...

    @abstractmethod
    async def synthesize(self, chunk: str, voice: str, speed: float, steps: int, seed: Optional[int]) -> Synthesis:
        """One prepared chunk (see tts/text.py) -> audio. Must not block the event loop."""

    # ── optional ──
    def unsupported_chars(self, text: str) -> List[str]:
        """Characters the model cannot read (checked before any synthesis)."""
        return []

    def details(self) -> Dict[str, Any]:
        return {}

    @property
    def default_voice(self) -> str:
        vs = self.voices()
        return next((v.id for v in vs if v.default), vs[0].id if vs else "")

    def has_voice(self, voice_id: str) -> bool:
        return any(v.id == voice_id for v in self.voices())

    def info(self, default: bool = False) -> TTSProviderInfo:
        hide = self.hide_internals
        return TTSProviderInfo(id=self.id, type="tts" if hide else self.type, model=self.public_model,
                               title=self.title, description=self.description, default=default,
                               loaded=self.loaded, capabilities=self.capabilities, voices=self.voices(),
                               details=self.details() if self.loaded and not hide else {})
