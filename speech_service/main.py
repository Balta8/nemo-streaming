"""FastAPI application: `uvicorn speech_service.main:app`."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from speech_service.api.routes import ApiError, router
from speech_service.api.tts_routes import router as tts_router
from speech_service.config import settings
from speech_service.stt.registry import registry
from speech_service.tts.registry import tts_registry
from speech_service.tts.service import SpeakError

logging.basicConfig(level=settings.log_level, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("speech_service")
UI = Path(__file__).parent / "ui" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.configure()                                   # bad config stops start-up here, with the reason
    await run_in_threadpool(registry.preload)
    for pid in registry.loaded_ids():                      # first GPU call compiles kernels: do it now
        try:
            await registry.get(pid).transcribe(np.zeros(16000, dtype=np.float32))
        except Exception as e:
            logger.warning(f"warm-up of {pid} failed: {e}")
    tts_registry.configure()                               # TTS is optional: no TTS_PROVIDERS_FILE = off
    await run_in_threadpool(tts_registry.preload)          # engines warm themselves up while loading
    logger.info(f"ready: stt {registry.loaded_ids()} (default {registry.default_id}), "
                f"tts {tts_registry.loaded_ids()} (default {tts_registry.default_id})")
    yield


app = FastAPI(title="Speech Studio",
              description="Arabic + English speech: streaming speech-to-text (NVIDIA Nemotron, NeMo) and streaming "
                          "text-to-speech (Supertonic 3, Arabic fine-tune) with per-chunk performance numbers.",
              version="2.0.0", lifespan=lifespan)

wildcard = "*" in settings.cors_origins
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=not wildcard,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.exception_handler(ApiError)
async def api_error(_: Request, e: ApiError):
    return JSONResponse(status_code=e.status, content={"error": {"code": e.code, "message": e.message}})


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, e: RequestValidationError):
    first = e.errors()[0] if e.errors() else {}
    where = ".".join(str(x) for x in first.get("loc", []) if x != "body")
    return JSONResponse(status_code=422, content={"error": {"code": "invalid_request",
                                                            "message": f"{where}: {first.get('msg', 'invalid')}"}})


@app.exception_handler(Exception)
async def unhandled(_: Request, e: Exception):
    logger.error(f"unhandled error: {e}", exc_info=True)
    return JSONResponse(status_code=500, content={"error": {"code": "server_error", "message": "internal error"}})


app.include_router(router)
app.include_router(tts_router)


@app.exception_handler(SpeakError)
async def speak_error(_: Request, e: SpeakError):
    return JSONResponse(status_code=e.status, content={"error": {"code": e.code, "message": e.message}})


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def ui():
    return HTMLResponse(UI.read_text(encoding="utf-8"))
