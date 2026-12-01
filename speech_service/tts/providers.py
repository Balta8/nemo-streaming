"""TTS providers.

    supertonic   Supertonic 3 (99M, 44.1 kHz) with our Arabic fine-tune: emotions + inline event tags
    habibi       Habibi-TTS (F5-TTS, 24 kHz) with our bot-voice fine-tune: same tags, voice from a reference clip
    dummy        no model, a soft tone per word; lets the API, UI and tests run on any laptop

A new engine = one TTSProvider subclass + an entry in PROVIDER_TYPES.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Type

import numpy as np

from speech_service.config import settings
from speech_service.tts.base import Synthesis, TTSProvider
from speech_service.tts.text import EMOTIONS, EVENTS, word_count
from speech_service.tts.types import TTSCapabilities, VoiceInfo

logger = logging.getLogger(__name__)


def _voice_list(specs: List[dict]) -> List[VoiceInfo]:
    out = []
    for i, v in enumerate(specs):
        out.append(VoiceInfo(id=v["id"], title=v.get("title", v["id"]), description=v.get("description", ""),
                             kind=v.get("kind", "trained" if "style" in v else "preset"),
                             default=bool(v.get("default", i == 0))))
    return out


class SupertonicProvider(TTSProvider):
    """options (paths relative to options.root, normally a mounted Modal volume):
        root, ttl, vocoder, code_dirs, stock_weights, onnx_dir, styles_dir, device, steps, cfg,
        voices: [{"id", "title", "style": "<voice_style.json>"} | {"id", "title", "preset": "M1"}]"""
    type = "supertonic"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.engine = None
        self._voices = _voice_list(self.options.get("voices", []))

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(sample_rate=44100, languages=["ar", "en"], emotions=list(EMOTIONS),
                               events=list(EVENTS), default_steps=int(self.options.get("steps", 8)))

    def voices(self) -> List[VoiceInfo]:
        return self._voices

    def load(self) -> None:
        from speech_service.engines.supertonic import SupertonicEngine
        o = dict(self.options)
        o.setdefault("device", settings.device)
        self.engine = SupertonicEngine(**{k: v for k, v in o.items() if k not in ("steps",)})
        self.engine.load()
        self.loaded = True
        logger.info(f"tts provider {self.id} ready ({len(self._voices)} voices)")

    def unsupported_chars(self, text: str) -> List[str]:
        return self.engine.unsupported_chars(text) if self.engine else []

    async def synthesize(self, chunk: str, voice: str, speed: float, steps: int, seed: Optional[int]) -> Synthesis:
        return await self.engine.synthesize(chunk, voice, speed, steps, seed)

    def details(self) -> Dict[str, Any]:
        return self.engine.get_info() if self.engine else {}


class HabibiProvider(TTSProvider):
    """Habibi-TTS (F5-TTS) bot fine-tune. options (relative to root): root, ckpt, vocab, tags, base_speed, device,
        voices: [{"id", "title", "ref_audio": "<wav>", "ref_text": "<txt file or the transcript>"}]"""
    type = "habibi"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.engine = None
        self._voices = _voice_list([dict(v, kind=v.get("kind", "trained")) for v in self.options.get("voices", [])])

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(sample_rate=24000, languages=["ar", "en"], emotions=list(EMOTIONS),
                               events=list(EVENTS), default_steps=int(self.options.get("steps", 8)))

    def voices(self) -> List[VoiceInfo]:
        return self._voices

    def load(self) -> None:
        from speech_service.engines.habibi import HabibiEngine
        o = dict(self.options)
        o.setdefault("device", settings.device)
        self.engine = HabibiEngine(**{k: v for k, v in o.items() if k not in ("steps",)})
        self.engine.load()
        self.loaded = True
        logger.info(f"tts provider {self.id} ready ({len(self._voices)} voices)")

    def unsupported_chars(self, text: str) -> List[str]:
        return self.engine.unsupported_chars(text) if self.engine else []

    async def synthesize(self, chunk: str, voice: str, speed: float, steps: int, seed: Optional[int]) -> Synthesis:
        return await self.engine.synthesize(chunk, voice, speed, steps, seed)

    def details(self) -> Dict[str, Any]:
        return self.engine.get_info() if self.engine else {}


class DummyTTSProvider(TTSProvider):
    """A quiet tone per word: real streaming, real timings shape, no model."""
    type = "dummy"
    _OK = re.compile(r"[؀-ۿA-Za-z\s.,!?؟،:;'\"()<>\-…]")

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(sample_rate=24000, emotions=list(EMOTIONS), events=list(EVENTS))

    def voices(self) -> List[VoiceInfo]:
        return _voice_list(self.options.get("voices", [{"id": "demo", "title": "Demo voice"}]))

    def load(self) -> None:
        self.loaded = True

    def unsupported_chars(self, text: str) -> List[str]:
        return sorted({c for c in text if not self._OK.match(c)})

    async def synthesize(self, chunk: str, voice: str, speed: float, steps: int, seed: Optional[int]) -> Synthesis:
        sr = self.capabilities.sample_rate
        seconds = max(0.3, (word_count(chunk) / 2.4 + 0.3 * chunk.count("<")) / speed)
        t = np.arange(int(seconds * sr)) / sr
        tone = 0.05 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 2.2 * t)))
        return Synthesis(pcm=(tone * 32767).astype(np.int16), queue_ms=0.0, gen_ms=2.0 * steps, vocoder_ms=1.0)


PROVIDER_TYPES: Dict[str, Type[TTSProvider]] = {p.type: p for p in (SupertonicProvider, HabibiProvider, DummyTTSProvider)}
