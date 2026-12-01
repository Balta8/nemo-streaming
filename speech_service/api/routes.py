"""HTTP + WebSocket API.

    GET  /health                       liveness, loaded models, open streams (no key needed)
    GET  /v1/providers                 models offered and what each can do
    POST /v1/transcriptions            upload a file -> transcript (json | text | srt | vtt)
    WS   /v1/stream?provider=&rate=    live audio in, interim/final text out

Every error has the same JSON shape: {"error": {"code": "...", "message": "..."}}.

Stream protocol
  client -> server  binary frames: int16 little-endian mono PCM at `rate` Hz (8000-96000, default 48000)
                    text frame {"type": "stop"}: no more audio; the server sends the last final and closes
  server -> client  {"type": "ready", ...}, then speech_start / speech_end / interim / final / eos,
                    {"type": "done"} after a stop, {"type": "error", "code": ..., "message": ...} on errors
  close codes       4400 bad request, 4401 bad API key, 4404 unknown provider, 4408 idle timeout,
                    4413 frame too large, 4429 too many streams, 4430 stream too long, 1011 server error
"""

import asyncio
import hmac
import json
import logging
import os
import time
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse

from speech_service.config import settings
from speech_service.core.audio import SR, AudioError, decode_file
from speech_service.core.metrics import metrics
from speech_service.stt.files import file_transcriber, to_srt, to_vtt
from speech_service.stt.registry import ID_RE, ProviderNotFound, registry
from speech_service.stt.types import ProviderInfo

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".webm", ".mp4", ".aac", ".wma", ".mkv"}
FORMATS = ("json", "text", "srt", "vtt")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


# ───────────────────────────── auth ─────────────────────────────
def key_ok(key: Optional[str]) -> bool:
    keys = settings.api_keys
    return not keys or (bool(key) and any(hmac.compare_digest(key, k) for k in keys))


def key_from_headers(headers) -> Optional[str]:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return headers.get("x-api-key")


async def require_key(request: Request) -> None:
    if not key_ok(key_from_headers(request.headers)):
        raise ApiError(401, "unauthorized", "missing or wrong API key")


async def get_provider(pid: Optional[str]):
    if pid and not ID_RE.match(pid):
        raise ApiError(400, "bad_provider", "invalid provider id")
    try:
        return await run_in_threadpool(registry.get, pid or None)     # first use loads the model
    except ProviderNotFound:
        raise ApiError(404, "unknown_provider", f"unknown provider {pid!r}; see GET /v1/providers")


# ───────────────────────────── routes ─────────────────────────────
@router.get("/health")
async def health():
    from speech_service.tts.registry import tts_registry
    return {"status": "ok", "default_provider": registry.default_id,
            "providers": {p.id: {"loaded": p.loaded} for p in registry.all()},
            "tts": {"enabled": tts_registry.enabled, "default_provider": tts_registry.default_id,
                    "providers": {p.id: {"loaded": p.loaded} for p in tts_registry.all()}},
            "auth": bool(settings.api_keys), "metrics": metrics.snapshot()}


@router.get("/v1/providers", response_model=list[ProviderInfo], dependencies=[Depends(require_key)])
async def list_providers():
    default = registry.default_id
    return [p.info(default=p.id == default) for p in registry.all()]


@router.post("/v1/transcriptions", dependencies=[Depends(require_key)],
             responses={200: {"content": {"application/json": {}, "text/plain": {}}}})
async def transcribe_file(
    file: UploadFile = File(..., description="wav, mp3, m4a, ogg, flac, webm, mp4 ..."),
    provider: Optional[str] = Form(None, description="provider id; empty = default"),
    response_format: str = Form("json", description="json | text | srt | vtt"),
):
    if response_format not in FORMATS:
        raise ApiError(400, "bad_format", f"response_format must be one of {FORMATS}")
    ext = os.path.splitext(file.filename or "")[1].lower()
    ctype = (file.content_type or "").lower()
    if ext not in ALLOWED_EXT and not ctype.startswith(("audio/", "video/")):
        raise ApiError(415, "unsupported_type", f"not an audio/video file ({file.filename!r}, {ctype or 'no type'})")
    limit = int(settings.max_upload_mb * 1024 * 1024)
    chunks, size = [], 0
    while True:                                   # read in pieces so a huge upload stops early
        part = await file.read(1 << 20)
        if not part:
            break
        size += len(part)
        if size > limit:
            raise ApiError(413, "file_too_large", f"file larger than {settings.max_upload_mb:.0f} MB")
        chunks.append(part)
    try:
        audio = await run_in_threadpool(decode_file, b"".join(chunks))
    except AudioError as e:
        raise ApiError(400, "bad_audio", str(e))
    seconds = len(audio) / SR
    if seconds < 0.1:
        raise ApiError(400, "audio_too_short", "the file has no audio")
    if seconds > settings.max_file_minutes * 60:
        raise ApiError(413, "audio_too_long", f"audio longer than {settings.max_file_minutes:g} minutes")

    p = await get_provider(provider)
    result = await file_transcriber.run(p, audio, filename=file.filename)
    logger.info(f"[{p.id}] file {seconds:.1f}s audio in {result.processing_s:.2f}s")
    if response_format == "text":
        return PlainTextResponse(result.text)
    if response_format == "srt":
        return PlainTextResponse(to_srt(result), media_type="application/x-subrip")
    if response_format == "vtt":
        return PlainTextResponse(to_vtt(result), media_type="text/vtt")
    return {**result.model_dump(), "rtf": round(result.rtf, 4)}


@router.websocket("/v1/stream")
async def stream(ws: WebSocket, provider: Optional[str] = Query(None), rate: str = Query("48000"),
                 api_key: Optional[str] = Query(None)):
    await ws.accept()

    async def send(payload: dict) -> None:
        try:
            await ws.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:
            pass                                    # client left; the receive loop notices

    async def fail(code: int, err: str, msg: str):
        await send({"type": "error", "code": err, "message": msg})
        try:
            await ws.close(code=code)
        except Exception:
            pass

    # browsers cannot set headers on WebSockets, so the key may also come as ?api_key=
    if not key_ok(api_key or key_from_headers(ws.headers)):
        return await fail(4401, "unauthorized", "missing or wrong API key")
    try:
        rate_i = int(rate)
    except ValueError:
        rate_i = -1
    if not settings.min_rate <= rate_i <= settings.max_rate:
        return await fail(4400, "bad_rate", f"rate must be an integer between {settings.min_rate} and {settings.max_rate}")
    if provider and not ID_RE.match(provider):
        return await fail(4400, "bad_provider", "invalid provider id")
    if metrics.open_streams >= settings.max_streams:
        return await fail(4429, "too_many_streams", "server is at its stream limit, try again shortly")
    try:
        p = await run_in_threadpool(registry.get, provider or None)
    except ProviderNotFound:
        return await fail(4404, "unknown_provider", f"unknown provider {provider!r}")

    session = p.open_stream(send, input_rate=rate_i)
    metrics.stream_opened()
    t0, audio_s = time.time(), 0.0
    max_frame = settings.max_frame_kb * 1024
    max_audio = settings.max_stream_minutes * 60
    await send({"type": "ready", "provider": p.id, "model": p.public_model, "rate": rate_i,
                "limits": {"max_frame_kb": settings.max_frame_kb, "max_stream_minutes": settings.max_stream_minutes,
                           "idle_s": settings.stream_idle_s}})
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=settings.stream_idle_s)
            except asyncio.TimeoutError:
                await session.finish()
                return await fail(4408, "idle_timeout", f"no audio for {settings.stream_idle_s:g} s")
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is not None:
                if len(data) > max_frame:
                    return await fail(4413, "frame_too_large", f"audio frames must be <= {settings.max_frame_kb} KB")
                if len(data) % 2:
                    return await fail(4400, "bad_frame", "PCM frames must contain whole 16-bit samples")
                audio_s += len(data) / 2 / rate_i
                if audio_s > max_audio:
                    await session.finish()
                    return await fail(4430, "stream_too_long", f"streams are limited to {settings.max_stream_minutes:g} minutes")
                await session.feed(data)
            elif msg.get("text"):
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    await send({"type": "error", "code": "bad_message", "message": "text frames must be JSON"})
                    continue
                if isinstance(cmd, dict) and cmd.get("type") == "stop":
                    await session.finish()
                    await send({"type": "done", "seconds": round(time.time() - t0, 1), "audio_s": round(audio_s, 1)})
                    await ws.close()
                    break
                await send({"type": "error", "code": "bad_message", "message": "unknown command (use {\"type\": \"stop\"})"})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"stream error: {e}", exc_info=True)
        await fail(1011, "server_error", "internal error")
    finally:
        await session.close()
        metrics.stream_closed()
