"""File transcription for any provider: cut at pauses, transcribe the pieces, stitch.

Pieces follow the speech: Silero VAD finds speech, neighbouring speech is
merged into pieces up to the provider's max_chunk_s (20 s for Nemotron, as
it was trained), and a piece that is one long breathless stretch is cut hard.
Each piece becomes one Segment with its start and end in the file, which is
what SRT/VTT subtitles are made from.
"""

import asyncio
import logging
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

from speech_service.stt.base import STTProvider
from speech_service.stt.types import Segment, Transcript

logger = logging.getLogger(__name__)

SR = 16000
PAD_S = 0.2              # audio kept around each piece so first/last sounds are not clipped
MAX_GAP_S = 1.0          # pauses shorter than this stay inside one piece
CONCURRENCY = 4          # pieces in flight at once per file

_vad = None
_vad_lock = threading.Lock()


def _speech_spans(audio: np.ndarray) -> List[Tuple[float, float]]:
    """Speech regions in seconds. A private Silero instance: the streaming VAD's model keeps
    per-call state and must not be reset by a file job running next to live calls."""
    global _vad
    import torch
    with _vad_lock:
        if _vad is None:
            model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad", onnx=False,
                                          trust_repo=True, verbose=False)
            _vad = (model, utils[0])
        model, get_ts = _vad
        ts = get_ts(torch.from_numpy(audio), model, sampling_rate=SR,
                    min_silence_duration_ms=300, speech_pad_ms=0)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def plan_pieces(spans: List[Tuple[float, float]], total_s: float, max_s: float) -> List[Tuple[float, float]]:
    """Merge speech spans into pieces no longer than max_s (padding included)."""
    limit = max_s - 2 * PAD_S
    pieces: List[List[float]] = []
    for s, e in spans:
        while e - s > limit:                         # one stretch longer than the model takes
            pieces.append([s, s + limit])
            s += limit
        if pieces and s - pieces[-1][1] <= MAX_GAP_S and e - pieces[-1][0] <= limit:
            pieces[-1][1] = e
        else:
            pieces.append([s, e])
    return [(max(0.0, s - PAD_S), min(total_s, e + PAD_S)) for s, e in pieces]


class FileTranscriber:
    async def run(self, provider: STTProvider, audio: np.ndarray,
                  filename: Optional[str] = None) -> Transcript:
        t0 = time.time()
        total = len(audio) / SR
        from speech_service.config import settings
        if settings.file_split == "fixed":         # no VAD (no torch): equal pieces, cut anywhere
            step = provider.capabilities.max_chunk_s - 2 * PAD_S
            spans = [(s, min(total, s + step)) for s in np.arange(0, total, step)] if total else []
        else:
            spans = await asyncio.get_running_loop().run_in_executor(None, _speech_spans, audio)
        pieces = plan_pieces(spans, total, provider.capabilities.max_chunk_s)
        logger.info(f"[{provider.id}] {filename or 'audio'}: {total:.1f}s -> {len(pieces)} pieces")

        gate = asyncio.Semaphore(CONCURRENCY)

        async def one(start: float, end: float) -> Segment:
            async with gate:
                text = await provider.transcribe(audio[int(start * SR):int(end * SR)])
            return Segment(start=round(start, 2), end=round(end, 2), text=text.strip())

        segments = await asyncio.gather(*(one(s, e) for s, e in pieces))
        segments = [s for s in segments if s.text]
        return Transcript(text=" ".join(s.text for s in segments), segments=segments,
                          duration_s=round(total, 2), processing_s=round(time.time() - t0, 3),
                          provider=provider.id, model=provider.public_model, filename=filename)


file_transcriber = FileTranscriber()


# ── subtitle formats ──
def _ts(sec: float, sep: str) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(t: Transcript) -> str:
    return "\n".join(f"{i}\n{_ts(s.start, ',')} --> {_ts(s.end, ',')}\n{s.text}\n"
                     for i, s in enumerate(t.segments, 1))


def to_vtt(t: Transcript) -> str:
    return "WEBVTT\n\n" + "\n".join(f"{_ts(s.start, '.')} --> {_ts(s.end, '.')}\n{s.text}\n"
                                    for s in t.segments)
