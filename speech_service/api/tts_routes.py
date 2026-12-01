"""Text-to-speech API.

    GET  /v1/tts/providers             TTS models, their voices and what they understand
    POST /v1/tts/speech                JSON SpeechRequest -> whole WAV (timings in X-TTS-* headers)
    WS   /v1/tts/stream                streamed speech with per-chunk timings

Stream protocol (one connection can say many things, one at a time)
  client -> server  {"type": "speak", ...SpeechRequest}     start speaking
                    {"type": "cancel"}                       stop after the chunk being made
  server -> client  {"type": "ready", "providers": [...], "default_provider": ..., "limits": {...}}
                    {"type": "start", "id": n, "provider", "voice", "sample_rate", "format": "pcm_s16le", "chunks": [...]}
                    per chunk: {"type": "chunk", "frames": n, ...ChunkStats} followed by n binary frames of int16
                    mono PCM (about 0.2 s each), so playback can start before the whole chunk has downloaded
                    {"type": "done", "id": n, "cancelled": bool, ...SpeechStats}
                    {"type": "error", "code", "message"}     bad request: the connection stays open
  close codes       4401 bad API key, 4408 idle, 4429 too many streams, 4503 TTS not configured, 1011 server error
"""

import asyncio
import io
import json
import logging
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import ValidationError

from speech_service.api.routes import ApiError, key_from_headers, key_ok, require_key
from speech_service.config import settings
from speech_service.core.metrics import metrics
from speech_service.stt.registry import ID_RE, ProviderNotFound
from speech_service.tts.registry import tts_registry
from speech_service.tts.service import SpeakError, plan, speak
from speech_service.tts.types import SpeechRequest, TTSProviderInfo

logger = logging.getLogger(__name__)
router = APIRouter()
FRAME_S = 0.2          # seconds of audio per binary frame on the stream


async def _provider(pid: Optional[str]):
    if not tts_registry.enabled:
        raise SpeakError(503, "tts_disabled", "text-to-speech is not configured on this server")
    if pid and not ID_RE.match(pid):
        raise SpeakError(400, "bad_provider", "invalid provider id")
    try:
        return await run_in_threadpool(tts_registry.get, pid or None)
    except ProviderNotFound:
        raise SpeakError(404, "unknown_provider", f"unknown TTS provider {pid!r}; see GET /v1/tts/providers")


def _limits() -> dict:
    return {"max_chars": settings.tts_max_chars, "speed": [settings.tts_min_speed, settings.tts_max_speed],
            "max_steps": settings.tts_max_steps, "max_first_chunk_words": settings.tts_max_first_words,
            "idle_s": settings.tts_stream_idle_s}


@router.get("/v1/tts/providers", response_model=list[TTSProviderInfo], dependencies=[Depends(require_key)])
async def list_tts_providers():
    if not tts_registry.enabled:
        raise ApiError(503, "tts_disabled", "text-to-speech is not configured on this server")
    default = tts_registry.default_id
    return [p.info(default=p.id == default) for p in tts_registry.all()]


@router.post("/v1/tts/speech", dependencies=[Depends(require_key)],
             responses={200: {"content": {"audio/wav": {}}}})
async def tts_speech(req: SpeechRequest):
    try:
        p = await _provider(req.provider)
        pl = plan(req, p)
    except SpeakError as e:
        raise ApiError(e.status, e.code, e.message)
    parts = []

    async def collect(_stats, pcm: bytes):
        parts.append(pcm)

    stats = await speak(p, pl, collect)
    buf = io.BytesIO()
    sf.write(buf, np.frombuffer(b"".join(parts), dtype=np.int16), pl.sample_rate, format="WAV", subtype="PCM_16")
    logger.info(f"[{p.id}/{pl.voice}] {stats.audio_s:.1f}s audio, first chunk {stats.first_chunk_ms:.0f} ms, rtf {stats.rtf}")
    return Response(buf.getvalue(), media_type="audio/wav", headers={
        "X-TTS-Provider": p.id, "X-TTS-Voice": pl.voice, "X-TTS-Chunks": str(stats.chunks),
        "X-TTS-Audio-Seconds": str(stats.audio_s), "X-TTS-First-Chunk-Ms": str(stats.first_chunk_ms),
        "X-TTS-Total-Ms": str(stats.total_ms), "X-TTS-RTF": str(stats.rtf)})


@router.websocket("/v1/tts/stream")
async def tts_stream(ws: WebSocket, api_key: Optional[str] = Query(None)):
    await ws.accept()
    lock = asyncio.Lock()

    async def send(payload: dict, frames: Optional[list] = None) -> None:
        try:
            async with lock:                                  # a chunk's JSON and its audio frames stay together
                await ws.send_text(json.dumps(payload, ensure_ascii=False))
                for f in frames or ():
                    await ws.send_bytes(f)
        except Exception:
            pass

    def split(pcm: bytes, sample_rate: int) -> list:
        step = max(2, int(sample_rate * FRAME_S) * 2)
        return [pcm[i:i + step] for i in range(0, len(pcm), step)] or [b""]

    async def send_chunk(req_id: int, stats, pcm: bytes, sample_rate: int) -> None:
        frames = split(pcm, sample_rate)
        await send({"type": "chunk", "id": req_id, "frames": len(frames), **stats.model_dump()}, frames)

    async def fail(code: int, err: str, msg: str):
        await send({"type": "error", "code": err, "message": msg})
        try:
            await ws.close(code=code)
        except Exception:
            pass

    if not key_ok(api_key or key_from_headers(ws.headers)):
        return await fail(4401, "unauthorized", "missing or wrong API key")
    if not tts_registry.enabled:
        return await fail(4503, "tts_disabled", "text-to-speech is not configured on this server")
    if metrics.tts_open_streams >= settings.tts_max_streams:
        return await fail(4429, "too_many_streams", "server is at its TTS stream limit, try again shortly")

    metrics.tts_stream(+1)
    await send({"type": "ready", "providers": [p.id for p in tts_registry.all()],
                "default_provider": tts_registry.default_id, "limits": _limits()})
    job: Optional[asyncio.Task] = None
    cancel = {"flag": False}
    n = 0

    async def run(req_id: int, provider, pl):
        try:
            await send({"type": "start", "id": req_id, "provider": provider.id, "voice": pl.voice,
                        "sample_rate": pl.sample_rate, "format": "pcm_s16le", "chunks": pl.chunks})
            stats = await speak(provider, pl, lambda s, pcm: send_chunk(req_id, s, pcm, pl.sample_rate),
                                lambda: cancel["flag"])
            await send({"type": "done", "id": req_id, "cancelled": cancel["flag"], **stats.model_dump()})
        except Exception as e:
            logger.error(f"tts stream error: {e}", exc_info=True)
            await send({"type": "error", "code": "server_error", "message": "speech generation failed"})

    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=settings.tts_stream_idle_s)
            except asyncio.TimeoutError:
                if job and not job.done():
                    continue
                return await fail(4408, "idle_timeout", f"nothing to say for {settings.tts_stream_idle_s:g} s")
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await send({"type": "error", "code": "bad_message", "message": "send JSON text frames"})
                continue
            try:
                cmd = json.loads(msg.get("text") or "")
            except ValueError:
                await send({"type": "error", "code": "bad_message", "message": "text frames must be JSON"})
                continue
            kind = cmd.get("type") if isinstance(cmd, dict) else None
            if kind == "cancel":
                if job and not job.done():
                    cancel["flag"] = True
                else:
                    await send({"type": "error", "code": "not_speaking", "message": "nothing to cancel"})
                continue
            if kind != "speak":
                await send({"type": "error", "code": "bad_message", "message": 'use {"type": "speak", "text": ...} or {"type": "cancel"}'})
                continue
            if job and not job.done():
                await send({"type": "error", "code": "busy", "message": "still speaking; cancel or wait for done"})
                continue
            try:
                req = SpeechRequest(**{k: v for k, v in cmd.items() if k != "type"})
            except ValidationError as e:
                first = e.errors()[0] if e.errors() else {}
                where = ".".join(str(x) for x in first.get("loc", []))
                await send({"type": "error", "code": "invalid_request", "message": f"{where}: {first.get('msg', 'invalid')}"})
                continue
            try:
                provider = await _provider(req.provider)
                pl = plan(req, provider)
            except SpeakError as e:
                await send({"type": "error", "code": e.code, "message": e.message})
                continue
            n += 1
            cancel["flag"] = False
            job = asyncio.create_task(run(n, provider, pl))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"tts stream error: {e}", exc_info=True)
        await fail(1011, "server_error", "internal error")
    finally:
        if job and not job.done():
            cancel["flag"] = True
            try:
                await asyncio.wait_for(job, timeout=30)
            except Exception:
                pass
        metrics.tts_stream(-1)
