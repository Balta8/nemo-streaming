"""FastAPI application: `uvicorn stt_service.main:app`."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from stt_service.api.routes import ApiError, router
from stt_service.config import settings
from stt_service.stt.registry import registry

logging.basicConfig(level=settings.log_level, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("stt_service")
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
    logger.info(f"ready: {registry.loaded_ids()} loaded, default {registry.default_id}")
    yield


app = FastAPI(title="Streaming Speech-to-Text",
              description="Arabic + English streaming speech-to-text (NVIDIA Nemotron, NeMo). "
                          "Live audio over WebSocket and file upload with timestamps.",
              version="1.0.0", lifespan=lifespan)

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


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def ui():
    return HTMLResponse(UI.read_text(encoding="utf-8"))
