"""Turn a SpeechRequest into streamed audio, the same way for every provider.

    plan(request, provider)  -> validated text, chunks, voice, settings   (or SpeakError with a stable code)
    speak(provider, plan, on_chunk, cancelled) -> SpeechStats             (on_chunk gets stats + PCM per chunk)

Chunks are generated one after another on the provider's worker and sent the moment each is ready, so the
listener starts hearing the first chunk while the next ones are still being made.
"""

import random
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional

import numpy as np

from speech_service.config import settings
from speech_service.core.metrics import metrics
from speech_service.tts.base import TTSProvider
from speech_service.tts.text import TextError, prepare, split_chunks, word_count
from speech_service.tts.types import ChunkStats, SpeechRequest, SpeechStats


class SpeakError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


@dataclass
class Plan:
    text: str
    chunks: List[str]
    voice: str
    speed: float
    steps: int
    seed: Optional[int]
    sample_rate: int


def plan(req: SpeechRequest, provider: TTSProvider) -> Plan:
    caps = provider.capabilities
    voice = req.voice or provider.default_voice
    if not provider.has_voice(voice):
        raise SpeakError(404, "unknown_voice", f"unknown voice {voice!r} for {provider.id}; "
                                               f"have {[v.id for v in provider.voices()]}")
    if not settings.tts_min_speed <= req.speed <= settings.tts_max_speed:
        raise SpeakError(400, "bad_speed", f"speed must be between {settings.tts_min_speed:g} and {settings.tts_max_speed:g}")
    steps = req.steps if req.steps is not None else caps.default_steps
    if not 1 <= steps <= settings.tts_max_steps:
        raise SpeakError(400, "bad_steps", f"steps must be between 1 and {settings.tts_max_steps}")
    if not 0 <= req.first_chunk_words <= settings.tts_max_first_words:
        raise SpeakError(400, "bad_first_chunk", f"first_chunk_words must be between 0 and {settings.tts_max_first_words}")
    if req.seed is not None and not 0 <= req.seed < 2 ** 31:
        raise SpeakError(400, "bad_seed", "seed must be between 0 and 2147483647")
    try:
        text = prepare(req.text, req.emotion, settings.tts_max_chars, caps.emotions, caps.events)
    except TextError as e:
        raise SpeakError(400, e.code, e.message)
    plain = " ".join(w for w in text.split() if not (w.startswith("<") and w.endswith(">")))
    bad = provider.unsupported_chars(plain)
    if bad:
        raise SpeakError(400, "unsupported_chars", "the model cannot read: " + " ".join(repr(c) for c in bad[:10]))
    return Plan(text=text, chunks=split_chunks(text, req.first_chunk_words), voice=voice, speed=req.speed,
                steps=steps, seed=req.seed, sample_rate=caps.sample_rate)


def _fade(pcm: np.ndarray, sr: int, ms: float = 4.0) -> np.ndarray:
    """Short fade in/out so chunks joined back to back do not click."""
    n = min(len(pcm) // 4, int(sr * ms / 1000))
    if n < 2:
        return pcm
    x = pcm.astype(np.float32)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x.astype(np.int16)


async def speak(provider: TTSProvider, p: Plan,
                on_chunk: Callable[[ChunkStats, bytes], Awaitable[None]],
                cancelled: Callable[[], bool] = lambda: False) -> SpeechStats:
    t0 = time.perf_counter()
    first, audio_s, compute_ms, done = None, 0.0, 0.0, 0
    # one seed for every chunk of a request: chunks drawn from unrelated noise drift apart in timbre
    seed = p.seed if p.seed is not None else random.randrange(2 ** 31)
    for i, chunk in enumerate(p.chunks):
        if cancelled():
            break
        s = await provider.synthesize(chunk, p.voice, p.speed, p.steps, seed)
        pcm = _fade(s.pcm, p.sample_rate)
        secs = len(pcm) / p.sample_rate
        ready = (time.perf_counter() - t0) * 1000
        first = ready if first is None else first
        audio_s += secs
        compute_ms += s.gen_ms + s.vocoder_ms
        stats = ChunkStats(index=i, text=chunk, words=word_count(chunk), queue_ms=round(s.queue_ms, 1),
                           gen_ms=round(s.gen_ms, 1), vocoder_ms=round(s.vocoder_ms, 1), audio_s=round(secs, 3),
                           rtf=round((s.gen_ms + s.vocoder_ms) / 1000 / max(secs, 1e-6), 4), ready_ms=round(ready, 1))
        await on_chunk(stats, pcm.tobytes())
        done += 1
    total = (time.perf_counter() - t0) * 1000
    if done:
        metrics.observe("tts_first_chunk_ms", first)
        metrics.add("tts_audio_s", audio_s)
        metrics.add("tts_compute_s", compute_ms / 1000)
    return SpeechStats(chunks=done, audio_s=round(audio_s, 3), first_chunk_ms=round(first or 0.0, 1),
                       total_ms=round(total, 1), rtf=round(compute_ms / 1000 / audio_s, 4) if audio_s else 0.0)
