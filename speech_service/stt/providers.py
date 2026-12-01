"""Providers: a model URI (where the weights are, see loaders.py) + an engine (how to run them).

    nemotron   NVIDIA Nemotron cache-aware streaming (NeMo), native streaming, batched on one GPU
    dummy      no model, fixed words; lets the API, UI and tests run on any laptop

A new engine = one STTProvider subclass + an entry in PROVIDER_TYPES.
"""

import asyncio
import logging
import time
from typing import Any, Dict, Type

import numpy as np

from speech_service.config import settings
from speech_service.core.audio import int16_to_float32, resample
from speech_service.stt.base import Send, STTProvider, StreamSession
from speech_service.stt.loaders import resolve_model
from speech_service.stt.types import Capabilities

logger = logging.getLogger(__name__)


class _NativeSession(StreamSession):
    """Adapter around the engine's own per-connection stream object."""

    def __init__(self, inner):
        self.inner = inner

    async def feed(self, pcm16: bytes) -> None:
        await self.inner.feed(pcm16)

    async def finish(self) -> None:
        await self.inner.finish()

    async def close(self) -> None:
        await self.inner.close()


class NemotronProvider(STTProvider):
    type = "nemotron"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.engine = None

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(native_streaming=True, max_chunk_s=20.0,
                            languages=self.options.get("languages", ["ar", "en"]))

    def load(self) -> None:
        from speech_service.engines.nemotron import NemotronBackend, NemotronConfig
        o = self.options
        left, right = (int(x) for x in str(o.get("att_context", settings.att_context)).split(","))
        ref = resolve_model(self.model).ref
        self.engine = NemotronBackend(NemotronConfig(
            model_name=ref, att_context=(left, right), lang=o.get("lang", settings.language),
            max_batch=int(o.get("max_batch", settings.max_batch)),
            endpoint_silence_ms=int(o.get("endpoint_silence_ms", settings.endpoint_silence_ms)),
            device=o.get("device", settings.device), amp=o.get("amp", settings.amp)))
        self.engine.load_model()
        self.loaded = True
        logger.info(f"provider {self.id} ready")

    async def transcribe(self, audio: np.ndarray) -> str:
        # offline pieces share the engine's single GPU thread with live calls
        return await asyncio.get_running_loop().run_in_executor(self.engine._gpu, self.engine.transcribe, audio)

    def open_stream(self, send: Send, input_rate: int = 48000) -> StreamSession:
        return _NativeSession(self.engine.create_stream(send, input_rate=input_rate))

    def details(self) -> Dict[str, Any]:
        return dict(self.engine.get_info()) if self.engine else {}


class _DummySession(StreamSession):
    """Fake live session: one word per 0.4 s of audio, a final every ~3 s and on stop."""

    def __init__(self, send: Send, rate: int):
        self.send, self.rate = send, rate
        self.seconds = 0.0
        self.words = []
        self.started = False

    async def feed(self, pcm16: bytes) -> None:
        x = resample(int16_to_float32(pcm16), self.rate)
        before = self.seconds
        self.seconds += len(x) / 16000
        if not self.started:
            self.started = True
            await self.send({"type": "speech_start"})
        if int(self.seconds / 0.4) > int(before / 0.4):
            self.words.append("كلام")
            await self.send({"type": "interim", "text": " ".join(self.words), "is_final": False,
                             "latency_ms": 5.0, "rtf": 0.01})
        if len(self.words) >= 8:
            await self._final()

    async def _final(self):
        if self.words:
            await self.send({"type": "final", "text": " ".join(self.words), "is_final": True,
                             "timestamp": time.time()})
            self.words = []

    async def finish(self) -> None:
        await self._final()

    async def close(self) -> None:
        pass


class DummyProvider(STTProvider):
    type = "dummy"

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(native_streaming=True, max_chunk_s=20.0)

    def load(self) -> None:
        self.loaded = True

    async def transcribe(self, audio: np.ndarray) -> str:
        return " ".join(["كلام"] * max(1, int(len(audio) / 16000 * 2.5)))

    def open_stream(self, send: Send, input_rate: int = 48000) -> StreamSession:
        return _DummySession(send, input_rate)


PROVIDER_TYPES: Dict[str, Type[STTProvider]] = {p.type: p for p in (NemotronProvider, DummyProvider)}
