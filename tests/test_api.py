"""API tests on the dummy provider: no GPU, no model, no torch.

    pip install -r requirements-dev.txt && pytest -q
"""
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["STT_PROVIDERS_FILE"] = str(ROOT / "config" / "providers.dummy.json")
os.environ["STT_FILE_SPLIT"] = "fixed"
os.environ["STT_API_KEYS"] = "test-key"
os.environ["STT_MAX_UPLOAD_MB"] = "1"
os.environ["STT_MAX_STREAM_MINUTES"] = "0.1"         # 6 s
os.environ["STT_STREAM_IDLE_S"] = "2"

import soundfile as sf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from speech_service.main import app  # noqa: E402

KEY = {"Authorization": "Bearer test-key"}


def wav(seconds=3.0, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    buf = io.BytesIO()
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, format="WAV")
    return buf.getvalue()


def pcm(seconds, rate=16000):
    return (np.zeros(int(seconds * rate), dtype=np.int16)).tobytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ── health / auth ──
def test_health_open(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["auth"] is True and j["providers"]["dummy"]["loaded"]


def test_ui(client):
    assert client.get("/").status_code == 200


def test_providers_need_key(client):
    r = client.get("/v1/providers")
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    r = client.get("/v1/providers", headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_providers_hide_internals(client):
    j = client.get("/v1/providers", headers=KEY).json()
    assert j[0]["id"] == "dummy" and j[0]["type"] == "stt" and j[0]["model"] == "Demo (no model)"


# ── file transcription ──
def test_transcribe_json(client):
    r = client.post("/v1/transcriptions", headers=KEY, files={"file": ("a.wav", wav(25), "audio/wav")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["duration_s"] == 25.0 and len(j["segments"]) == 2 and j["segments"][0]["start"] == 0.0


def test_transcribe_srt_and_text(client):
    r = client.post("/v1/transcriptions", headers=KEY, data={"response_format": "srt"},
                    files={"file": ("a.wav", wav(3), "audio/wav")})
    assert r.status_code == 200 and "-->" in r.text
    r = client.post("/v1/transcriptions", headers=KEY, data={"response_format": "text"},
                    files={"file": ("a.wav", wav(3), "audio/wav")})
    assert r.status_code == 200 and "كلام" in r.text


@pytest.mark.parametrize("files,data,status,code", [
    ({"file": ("a.wav", wav(3), "audio/wav")}, {"response_format": "pdf"}, 400, "bad_format"),
    ({"file": ("a.txt", b"hello", "text/plain")}, {}, 415, "unsupported_type"),
    ({"file": ("a.wav", b"", "audio/wav")}, {}, 400, "bad_audio"),
    ({"file": ("a.wav", b"\x00" * (2 * 1024 * 1024), "audio/wav")}, {}, 413, "file_too_large"),
    ({"file": ("a.wav", wav(3), "audio/wav")}, {"provider": "nope"}, 404, "unknown_provider"),
    ({"file": ("a.wav", wav(3), "audio/wav")}, {"provider": "../etc"}, 400, "bad_provider"),
])
def test_transcribe_validation(client, files, data, status, code):
    r = client.post("/v1/transcriptions", headers=KEY, files=files, data=data)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code


def test_transcribe_missing_file(client):
    r = client.post("/v1/transcriptions", headers=KEY)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


# ── streaming ──
def test_stream_happy_path(client):
    with client.websocket_connect("/v1/stream?rate=16000&api_key=test-key") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["rate"] == 16000
        for _ in range(10):
            ws.send_bytes(pcm(0.2))
        ws.send_text(json.dumps({"type": "stop"}))
        types = []
        while True:
            m = ws.receive_json()
            types.append(m["type"])
            if m["type"] == "done":
                break
        assert "speech_start" in types and "interim" in types and "final" in types


def _close_code(client, url, frames=(), text=None):
    with client.websocket_connect(url) as ws:
        msgs = []
        try:
            for f in frames:
                ws.send_bytes(f)
            if text is not None:
                ws.send_text(text)
            while True:
                msgs.append(ws.receive_json())
        except WebSocketDisconnect as e:
            return e.code, msgs


@pytest.mark.parametrize("url,code", [
    ("/v1/stream?rate=16000", 4401),
    ("/v1/stream?rate=16000&api_key=wrong", 4401),
    ("/v1/stream?rate=100&api_key=test-key", 4400),
    ("/v1/stream?rate=abc&api_key=test-key", 4400),
    ("/v1/stream?rate=16000&provider=nope&api_key=test-key", 4404),
])
def test_stream_rejects(client, url, code):
    got, msgs = _close_code(client, url)
    assert got == code and msgs[-1]["type"] == "error"


def test_stream_odd_frame(client):
    got, _ = _close_code(client, "/v1/stream?rate=16000&api_key=test-key", frames=[b"\x00\x01\x02"])
    assert got == 4400


def test_stream_frame_too_large(client):
    got, _ = _close_code(client, "/v1/stream?rate=16000&api_key=test-key", frames=[b"\x00" * (300 * 1024)])
    assert got == 4413


def test_stream_too_long(client):
    got, msgs = _close_code(client, "/v1/stream?rate=16000&api_key=test-key", frames=[pcm(1.0)] * 8)
    assert got == 4430 and msgs[-1]["code"] == "stream_too_long"


def test_stream_bad_text_keeps_open(client):
    with client.websocket_connect("/v1/stream?rate=16000&api_key=test-key") as ws:
        ws.receive_json()
        ws.send_text("not json")
        assert ws.receive_json()["code"] == "bad_message"
        ws.send_text(json.dumps({"type": "stop"}))
        while ws.receive_json()["type"] != "done":
            pass


def test_stream_idle_timeout(client):
    got, msgs = _close_code(client, "/v1/stream?rate=16000&api_key=test-key")
    assert got == 4408 and msgs[-1]["code"] == "idle_timeout"
