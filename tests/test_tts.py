"""Text-to-speech tests on the dummy TTS provider: no GPU, no model, no torch.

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
os.environ.setdefault("STT_PROVIDERS_FILE", str(ROOT / "config" / "providers.dummy.json"))
os.environ.setdefault("STT_FILE_SPLIT", "fixed")
os.environ.setdefault("STT_API_KEYS", "test-key")

import soundfile as sf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from speech_service.main import app  # noqa: E402
from speech_service.tts.text import TextError, prepare, split_chunks  # noqa: E402

KEY = {"Authorization": "Bearer test-key"}
WS = "/v1/tts/stream?api_key=test-key"
SAY = "أهلا وسهلا! <laugh> يسعدني أخدمك اليوم. طلبك وصل قبل الموعد، والحين تقدر تتابعه من التطبيق."


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ── text rules (pure functions) ──
def test_prepare_cleans_text():
    t = prepare("  أَهْلًا   وسهلا؛ <Short Pause> تفضّل  ")
    assert t == "أهلا وسهلا، <short-pause> تفضل"


def test_prepare_emotion_moves_to_front():
    assert prepare("<sad> للأسف تأخر الطلب").startswith("<sad> ")
    assert prepare("للأسف تأخر الطلب", emotion="calm").startswith("<calm> ")


@pytest.mark.parametrize("text,emotion,code", [
    ("", None, "empty_text"),
    ("<laugh> <sigh>", None, "empty_text"),
    ("أهلا <dance> وسهلا", None, "bad_tag"),
    ("أهلا <happy> وسهلا", None, "bad_tag"),
    ("<happy> <sad> أهلا", None, "bad_tag"),
    ("أهلا > وسهلا", None, "bad_tag"),
    ("<happy> أهلا", "sad", "bad_emotion"),
    ("أهلا", "excited", "bad_emotion"),
    ("ا" * 3000, None, "text_too_long"),
])
def test_prepare_rejects(text, emotion, code):
    with pytest.raises(TextError) as e:
        prepare(text, emotion, max_chars=2000)
    assert e.value.code == code


@pytest.mark.parametrize("n,words", [
    (0, "صفر"), (7, "سبعة"), (11, "أحد عشر"), (12, "اثنا عشر"), (15, "خمسة عشر"), (20, "عشرين"),
    (25, "خمسة وعشرين"), (100, "مية"), (200, "ميتين"), (305, "ثلاثمية وخمسة"), (1000, "ألف"), (2000, "ألفين"),
    (2026, "ألفين وستة وعشرين"), (3000, "ثلاثة آلاف"), (15000, "خمسة عشر ألف"), (1250000, "مليون وميتين وخمسين ألف"),
])
def test_cardinal(n, words):
    from speech_service.tts.numbers import cardinal
    assert cardinal(n) == words


@pytest.mark.parametrize("text,expected", [
    ("حجزك يوم 2026-06-10", "حجزك يوم العاشر من يونيو ألفين وستة وعشرين"),
    ("الموعد 21/03/2026", "الموعد الحادي والعشرين من مارس ألفين وستة وعشرين"),
    ("الساعة 14:30", "الساعة أربعة عشر ونص"),
    ("خصم 15%", "خصم خمسة عشر بالمية"),
    ("السعر 3.5 مليون", "السعر ثلاثة فاصلة خمسة مليون"),
    ("من 5-10 دقايق", "من خمسة إلى عشرة دقايق"),
    ("رقم الطلب 5729183", "رقم الطلب خمسة سبعة اثنين تسعة واحد ثمانية ثلاثة"),
    ("اتصل على 0501234", "اتصل على صفر خمسة صفر واحد اثنين ثلاثة أربعة"),
    ("المبلغ ٢٥٠ ريال", "المبلغ ميتين وخمسين ريال"),
    ("1,250,000 ريال", "مليون وميتين وخمسين ألف ريال"),
])
def test_verbalize(text, expected):
    from speech_service.tts.numbers import verbalize
    assert verbalize(text) == expected


def test_prepare_list_with_numbers_and_lines():
    text = "مناطق التملك الحر في قطر\n1- منطقة القصار (المنطقة الإدارية) .\n2- الدفنة .\n10- مشروع منتجع وشاطئ سميسمة ."
    assert prepare(text) == ("مناطق التملك الحر في قطر. واحد، منطقة القصار (المنطقة الإدارية). اثنين، الدفنة. "
                             "عشرة، مشروع منتجع وشاطئ سميسمة.")


def test_prepare_digits_off():
    with pytest.raises(TextError) as e:
        prepare("رقم 7", numbers=False)
    assert e.value.code == "digits_not_supported"


def test_split_first_chunk_and_emotion_per_chunk():
    chunks = split_chunks(prepare(SAY, emotion="happy"), first_words=3)
    assert len(chunks) >= 2
    assert all(c.startswith("<happy> ") for c in chunks)
    assert chunks[0].endswith("،") or chunks[0].endswith("!")
    assert len(chunks[0].split()) <= 6                       # emotion + 3 words (+ an attached tag)


def test_split_whispering_carries_over():
    chunks = split_chunks(prepare("تم الحجز. <whispering> وبيني وبينك العرض هذا ما يتكرر. خلك قريب منا."), 0, min_words=2)
    assert "<whispering>" in chunks[1] and chunks[2].startswith("<whispering>")


def test_split_whole_first_sentence_when_zero():
    chunks = split_chunks(prepare("أهلا وسهلا بك في خدمتنا اليوم يا عزيزي العميل. كيف أقدر أساعدك في طلبك الحالي اليوم؟"), 0, min_words=5)
    assert chunks == ["أهلا وسهلا بك في خدمتنا اليوم يا عزيزي العميل.", "كيف أقدر أساعدك في طلبك الحالي اليوم؟"]


def test_split_joins_short_sentences():
    text = prepare("المناطق:\n1- منطقة القصار.\n2- الدفنة.\n3- عنيزة.\n4- اللؤلؤة.\n5- لوسيل.\n6- الخرايج.\n7- جبل ثعيلب.\nملاحظة مهمة")
    chunks = split_chunks(text, first_words=3)
    assert all(len(c.split()) >= 5 for c in chunks[1:]), chunks      # no 2-3 word chunks after the first
    assert " ".join(chunks).replace("،،", "،") .count("لوسيل") == 1


# ── REST ──
def test_health_lists_tts(client):
    j = client.get("/health").json()
    assert j["tts"]["enabled"] and j["tts"]["providers"]["demo"]["loaded"]


def test_tts_providers(client):
    assert client.get("/v1/tts/providers").status_code == 401
    j = client.get("/v1/tts/providers", headers=KEY).json()
    assert j[0]["id"] == "demo" and j[0]["type"] == "tts" and [v["id"] for v in j[0]["voices"]] == ["demo", "demo2"]
    assert "laugh" in j[0]["capabilities"]["events"]


def test_speech_wav(client):
    r = client.post("/v1/tts/speech", headers=KEY, json={"text": SAY, "voice": "demo2", "emotion": "happy"})
    assert r.status_code == 200, r.text
    audio, sr = sf.read(io.BytesIO(r.content))
    assert sr == 24000 and len(audio) / sr == pytest.approx(float(r.headers["X-TTS-Audio-Seconds"]), abs=0.01)
    assert int(r.headers["X-TTS-Chunks"]) >= 2 and r.headers["X-TTS-Voice"] == "demo2"
    assert float(r.headers["X-TTS-First-Chunk-Ms"]) <= float(r.headers["X-TTS-Total-Ms"])


@pytest.mark.parametrize("body,status,code", [
    ({"text": "أهلا", "provider": "nope"}, 404, "unknown_provider"),
    ({"text": "أهلا", "provider": "../x"}, 400, "bad_provider"),
    ({"text": "أهلا", "voice": "nobody"}, 404, "unknown_voice"),
    ({"text": "أهلا", "speed": 3}, 400, "bad_speed"),
    ({"text": "أهلا", "steps": 0}, 400, "bad_steps"),
    ({"text": "أهلا", "first_chunk_words": 50}, 400, "bad_first_chunk"),
    ({"text": "أهلا", "seed": -1}, 400, "bad_seed"),
    ({"text": "أهلا ☃"}, 400, "unsupported_chars"),
    ({"text": "ا " * 200}, 400, "text_too_long"),
    ({"speed": 1}, 422, "invalid_request"),
])
def test_speech_validation(client, body, status, code):
    r = client.post("/v1/tts/speech", headers=KEY, json=body)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code


def test_speech_needs_key(client):
    r = client.post("/v1/tts/speech", json={"text": "أهلا"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


# ── streaming ──
def _until_done(ws):
    """Messages, plus the audio of each chunk (its frames joined)."""
    msgs, audio = [], []
    while True:
        m = ws.receive()
        if m.get("bytes") is not None:
            audio[-1] += m["bytes"]
            continue
        j = json.loads(m["text"])
        msgs.append(j)
        if j["type"] == "chunk":
            audio.append(b"")
        if j["type"] in ("done", "error"):
            return msgs, audio


def test_stream_happy_path(client):
    with client.websocket_connect(WS) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["default_provider"] == "demo" and ready["limits"]["max_chars"] == 300
        ws.send_text(json.dumps({"type": "speak", "text": SAY, "first_chunk_words": 3}))
        msgs, audio = _until_done(ws)
        start, chunks, done = msgs[0], [m for m in msgs if m["type"] == "chunk"], msgs[-1]
        assert start["type"] == "start" and start["format"] == "pcm_s16le" and start["sample_rate"] == 24000
        assert len(chunks) == len(start["chunks"]) == len(audio) == done["chunks"]
        assert all(abs(len(a) / 2 / 24000 - c["audio_s"]) < 0.001 for a, c in zip(audio, chunks))
        assert all(c["frames"] == -(-round(c["audio_s"] * 24000) // 4800) for c in chunks)   # 0.2 s frames
        assert {"queue_ms", "gen_ms", "vocoder_ms", "rtf", "ready_ms"} <= set(chunks[0])
        assert done["type"] == "done" and not done["cancelled"] and done["first_chunk_ms"] <= done["total_ms"]
        ws.send_text(json.dumps({"type": "speak", "text": "مرة ثانية"}))   # same connection, next request
        msgs, _ = _until_done(ws)
        assert msgs[-1]["type"] == "done" and msgs[-1]["id"] == 2


def test_stream_bad_requests_keep_connection(client):
    with client.websocket_connect(WS) as ws:
        ws.receive_json()
        for payload, code in ((b"\x00\x01", "bad_message"), ("not json", "bad_message"),
                              (json.dumps({"type": "dance"}), "bad_message"),
                              (json.dumps({"type": "cancel"}), "not_speaking"),
                              (json.dumps({"type": "speak"}), "invalid_request"),
                              (json.dumps({"type": "speak", "text": "أهلا", "voice": "x"}), "unknown_voice"),
                              (json.dumps({"type": "speak", "text": "أهلا ☃"}), "unsupported_chars")):
            ws.send_bytes(payload) if isinstance(payload, bytes) else ws.send_text(payload)
            m = ws.receive_json()
            assert m["type"] == "error" and m["code"] == code, m
        ws.send_text(json.dumps({"type": "speak", "text": "أهلا وسهلا"}))
        assert _until_done(ws)[0][-1]["type"] == "done"


def _close_code(client, url):
    with client.websocket_connect(url) as ws:
        msgs = []
        try:
            while True:
                msgs.append(ws.receive_json())
        except WebSocketDisconnect as e:
            return e.code, msgs


@pytest.mark.parametrize("url,code", [("/v1/tts/stream", 4401), ("/v1/tts/stream?api_key=wrong", 4401)])
def test_stream_auth(client, url, code):
    got, msgs = _close_code(client, url)
    assert got == code and msgs[-1]["code"] == "unauthorized"


def test_stream_idle_timeout(client):
    got, msgs = _close_code(client, WS)
    assert got == 4408 and msgs[-1]["code"] == "idle_timeout"


# ───────────── Habibi provider (no model needed) ─────────────

def test_habibi_voice_needs_reference():
    from speech_service.stt.registry import ConfigError
    from speech_service.tts.registry import _validate
    spec = {"providers": [{"id": "h", "type": "habibi", "model": "m", "options": {"voices": [{"id": "bot"}]}}]}
    with pytest.raises(ConfigError, match="ref_audio"):
        _validate(spec)
    spec["providers"][0]["options"]["voices"][0].update(ref_audio="r.wav", ref_text="r.txt")
    assert _validate(spec)


def test_habibi_text_encoding_matches_training():
    from speech_service.engines.habibi import HabibiEngine
    eng = HabibiEngine()
    eng.tags = {"happy": "", "short-pause": ""}
    out = eng.encode("<happy> أَهْلاً، كيف حالك؟ <short-pause> تمام؛ شكرا")
    assert out == " أهلا, كيف حالك?  تمام, شكرا"


def test_studio_config_is_valid():
    from speech_service.tts.registry import _validate
    spec = json.load(open(Path(__file__).resolve().parents[1] / "config" / "tts.studio.json", encoding="utf-8"))
    assert [p["type"] for p in _validate(spec)["providers"]] == ["supertonic", "supertonic", "habibi"]
