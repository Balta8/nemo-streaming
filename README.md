# Speech Studio: streaming speech-to-text and text-to-speech (Arabic + English)

One service, one API, one UI for both directions of Arabic speech:

- **Speech-to-text:**
  - Built on **NVIDIA Nemotron 3.5 streaming** (NeMo, cache-aware FastConformer RNN-T, 0.6B).
  - Streams text back while the person speaks (320 ms chunks).
  - Transcribes uploaded files with timestamps.
  - Writes English words inside Arabic speech in Latin letters (code-switching).
- **Text-to-speech:**
  - Three models, picked per request:
    - **Supertonic 3** (99M, 44.1 kHz), our Arabic fine-tune: MSA, Qatari, and mixed Arabic/English.
      Two voices are trained: the bot voice and the company voice.
    - **Habibi-TTS** (F5-TTS, 24 kHz), fine-tuned on the bot voice.
  - Emotions (`<happy>`, `<sad>`, `<calm>`, `<angry>`) and inline sound events (`<laugh>`, `<sigh>`, `<breath>`, …).
  - Streams audio chunk by chunk, with server and client timings for every chunk.

It includes:
- A **FastAPI backend**:
  - Speech-to-text: a WebSocket for live audio and a REST endpoint for files.
  - Text-to-speech: a WebSocket for streamed speech and a REST endpoint for a whole WAV.
- A **web UI** ("استوديو صدى") with four tabs:
  - **Live:** microphone, word-by-word text, latency metrics.
  - **File:** timestamped transcript; exports TXT, SRT, VTT and JSON.
  - **Speech:**
    - Model and voice choice; emotion and event buttons.
    - Streamed playback, with a 3D pearl that follows the audio.
    - Time to first audio, RTF, stalls, a per-chunk timeline and table, history, and WAV download.
    - Compare mode runs the same text on every model in turn.
  - **Voices:** every voice of every model.
- **Deployment** files for Modal (serverless GPU) and Docker.
- **Training** ([`training/`](training/README.md)): how every TTS voice was made: data generation, fine-tunes,
  voice conversion for new voices, evaluation, and the experiment log ([`docs/training/`](docs/training/EXPERIMENTS.md)).

## Architecture

```
browser ── WS /v1/stream (PCM16) ──► api/routes.py ──► stt/registry.py ──► stt/providers.py ──► engines/nemotron.py
        ── POST /v1/transcriptions ─►               └► stt/files.py (VAD split ≤ 20 s, timestamps, SRT/VTT)
        ── WS /v1/tts/stream ───────► api/tts_routes.py ──► tts/service.py (validate, chunk, stream, time)
        ── POST /v1/tts/speech ─────►                          └► tts/registry.py ──► tts/providers.py ──► engines/supertonic.py
                                                                                                      └► engines/habibi.py
```

| Text-to-speech module | Role |
|---|---|
| `speech_service/tts/text.py` | Text rules: undiacritize, normalise punctuation and tags, reject digits and unknown tags, cut into chunks (a short first chunk for fast first audio, then sentences; the emotion is repeated per chunk; `<whispering>` carries over) |
| `speech_service/tts/base.py` | The provider contract: `load`, `voices`, `synthesize(chunk)`. Streaming and metrics come for free |
| `speech_service/tts/service.py` | Validates a request, streams chunks as they are made, and measures queue, generation, vocoder and real-time factor per chunk |
| `speech_service/tts/registry.py` | Which TTS models and voices are served (`TTS_PROVIDERS_FILE`), validated at start-up |
| `speech_service/engines/supertonic.py` | Supertonic 3 in PyTorch with our weights, one GPU worker thread, and the port's O(L²) relative-position loop replaced (identical output) |
| `speech_service/engines/habibi.py` | Habibi-TTS (F5-TTS) with our bot fine-tune. A voice is a reference clip. Tags map to the private-use characters used in training. Quality: nfe = steps × 4. Speed × 0.9 |

| Module | Role |
|---|---|
| `speech_service/engines/nemotron.py` | Cache-aware streaming: per-connection encoder caches and RNN-T state, all live streams batched into one GPU step, Silero VAD for end-of-sentence |
| `speech_service/stt/base.py` | The provider contract: `load`, `transcribe`, `open_stream`; any engine plugs in behind it |
| `speech_service/stt/loaders.py` | Model sources: `hf://`, `modal://`, local path, or a plain NeMo model id |
| `speech_service/stt/registry.py` | Which models are served (env var or JSON file), validated at start-up |
| `speech_service/stt/files.py` | Long files are cut at pauses into pieces of 20 s or less, transcribed in parallel and returned as timestamped segments |
| `speech_service/api/routes.py` | HTTP and WebSocket API, input validation, API keys |
| `speech_service/ui/index.html` | Single-file UI, no build step, right-to-left Arabic, light and dark themes |

## Quick start: no GPU (demo provider)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
STT_PROVIDERS_FILE=config/providers.dummy.json STT_FILE_SPLIT=fixed TTS_PROVIDERS_FILE=config/tts.dummy.json \
  uvicorn speech_service.main:app --port 8000
```

Then open:
- http://localhost:8000 for the UI.
- http://localhost:8000/docs for the OpenAPI documentation.

## Real model: CUDA GPU

```bash
pip install -r requirements-gpu.txt
# .env: STT_MODEL=hf://your-org/your-model/model.nemo  (or a local .nemo path), HF_TOKEN if the repo is private
uvicorn speech_service.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t nemo-streaming .
docker run --gpus all -p 8000:8000 --env-file .env nemo-streaming
```

### Modal (serverless GPU, scales to zero)

```bash
pip install modal && modal setup
modal secret create stt-keys STT_API_KEYS=key1,key2        # API keys stay out of the image
# .env: STT_MODAL_SECRETS=stt-keys   (plus hf-token if the model is private)
modal deploy deploy/modal_app.py
```

Notes on the Modal setup:
- **GPU:** the GPU is L4, with A10G as the fallback when no L4 is free. Containers shut down after 5 minutes without traffic.
- **Cold start:** the first request after a shutdown takes about 1–2 minutes while the model loads.
- **Model on a Modal volume:** set `STT_MODAL_VOLUME=<name>` and `STT_MODEL=modal://<name>/path/model.nemo`.
- **Text-to-speech:**
  - In `.env`, set `TTS_MODAL_VOLUME=supertonic-ar` and `TTS_PROVIDERS_FILE=config/tts.studio.json`.
  - The volume is mounted at `/tts`. It holds the Supertonic code, the stock assets, our weights in
    `best/<date>/` and the Habibi files in `habibi/`.
  - Models served (`config/tts.studio.json`):

    | id | model | weights |
    |---|---|---|
    | `sada-bot` (default) | Supertonic, bot voice, 11.3 h | `best/2026-11-29-bot/` |
    | `sada-company` | Supertonic, company voice (voice-converted data) | `best/2026-11-29-company-v2/` |
    | `habibi-bot` | Habibi (F5-TTS), bot voice | `habibi/` |

  - The image installs `f5-tts` next to NeMo. A build step checks that both import together.
  - **Live:** the deployed URL is printed by `modal deploy` (it is open, with no API key, for the internal team; keep it out of public places). If the app is removed from Modal, run `modal deploy deploy/modal_app.py` again, then stop any old container with `modal container stop -y <id>`.
  - Paths in the config are relative to `/tts`.
  - Check the real engine on a GPU without deploying: `modal run deploy/smoke_tts.py` (it saves the audio to
    `smoke_tts/`). On an L4, the first chunk is ready in about 330 ms and the RTF is about 0.09.

## API

| Call | |
|---|---|
| `GET /health` | Liveness, loaded models, open streams, latency percentiles (no key) |
| `GET /v1/providers` | Models served and their capabilities |
| `POST /v1/transcriptions` | Multipart fields: `file`, optional `provider`, and `response_format` (`json`, `text`, `srt` or `vtt`) |
| `WS /v1/stream?rate=48000&provider=` | Live transcription |
| `GET /v1/tts/providers` | TTS models, their voices, emotions and event tags |
| `POST /v1/tts/speech` | JSON `{text, provider?, voice?, emotion?, speed, steps?, first_chunk_words, seed?}`. Returns a WAV; timings in the `X-TTS-*` headers |
| `WS /v1/tts/stream` | Streamed speech with per-chunk timings |

**TTS stream protocol.** One connection can say many things, one at a time.
- **Client to server:**
  - `{"type":"speak", ...same fields as POST /v1/tts/speech}`
  - `{"type":"cancel"}`
- **Server to client:**
  - `ready`, with the providers and limits.
  - `start`, with the chunks it will say, the `sample_rate`, and `format: pcm_s16le`.
  - For every chunk, a `chunk` message followed by `frames` binary frames of int16 mono PCM (about 0.2 s each, so
    playback can start before the whole chunk has downloaded). The `chunk` message
    carries `queue_ms`, `gen_ms`, `vocoder_ms`, `audio_s`, `rtf` and `ready_ms`.
  - `done`, with `first_chunk_ms`, `total_ms`, `audio_s`, `rtf` and `cancelled`.
  - `error`. A bad request keeps the connection open.

**Authentication.** When `STT_API_KEYS` is set, send `Authorization: Bearer <key>` or `X-API-Key`. On the
WebSocket, use `?api_key=` instead, because browsers can't set headers there.

**Stream protocol.**
- **Client to server:** binary frames of int16 little-endian mono PCM at `rate` Hz. Send the text frame `{"type":"stop"}` to finish.
- **Server to client:**
  - `ready`
  - `speech_start` and `speech_end`
  - `interim`, which carries `text`, `latency_ms` and `rtf`
  - `final`
  - `eos`
  - `done`
  - `error`, which carries `code` and `message`

**Errors.** Every HTTP error returns the same shape: `{"error": {"code": "...", "message": "..."}}`.

## Validation and limits

All limits are set with environment variables; see `.env.example`.

| Check | Response |
|---|---|
| Wrong or missing API key | HTTP 401 / WS close 4401 |
| Unknown or malformed provider id | 404 / 400, WS 4404 / 4400 |
| Not an audio/video file, unreadable or empty audio | 415 / 400 |
| Upload above `STT_MAX_UPLOAD_MB`, audio above `STT_MAX_FILE_MINUTES` | 413 |
| Sample rate outside 8–96 kHz, odd-sized PCM frame | WS 4400 |
| Frame above `STT_MAX_FRAME_KB` | WS 4413 |
| More than `STT_MAX_STREAMS` live streams | WS 4429 |
| Stream longer than `STT_MAX_STREAM_MINUTES` | last final sent, then WS 4430 |
| No audio for `STT_STREAM_IDLE_S` | last final sent, then WS 4408 |
| Malformed settings or provider file | the server refuses to start and names the bad value |
| TTS: empty text, or only tags | 400 `empty_text` |
| TTS: text above `TTS_MAX_CHARS` | 400 `text_too_long` |
| TTS: digits are read as Arabic words (dates, times, list markers, %, decimals, ranges; 7+ digits or a leading zero digit by digit), see `tts/numbers.py` | — |
| TTS: unknown tag, emotion not at the start, two emotions, unbalanced `<` `>` | 400 `bad_tag` / `bad_emotion` |
| TTS: characters the model cannot read | 400 `unsupported_chars` (lists them) |
| TTS: speed, steps, first-chunk words or seed out of range | 400 `bad_speed` / `bad_steps` / `bad_first_chunk` / `bad_seed` |
| TTS: unknown model or voice | 404 `unknown_provider` / `unknown_voice` |
| TTS: not configured | 503 `tts_disabled`, WS 4503 |
| TTS stream: more than `TTS_MAX_STREAMS`, or nothing to say for `TTS_STREAM_IDLE_S` | WS 4429 / 4408 |

The TTS text is cleaned before any check:
- Diacritics and tatweel are removed.
- `؛` becomes `،`.
- `<Short Pause>` becomes `<short-pause>`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 89 tests run on the demo providers with no GPU. They cover:
- Auth, file upload, the output formats, and both stream protocols.
- The TTS text rules and chunking, number reading, and the Habibi config and tag encoding.
- Every validation rule above.

## Model

The fine-tuned model was trained on 164.7 h of Arabic speech (MSA plus Gulf, Levantine, Egyptian, Iraqi,
Yemeni, Sudanese and Libyan dialects). Labels were re-transcribed with Azure Speech, and English words were
written in Latin letters.

WER (lower is better), against the same reference text for every model:

| | NVIDIA base | Fine-tuned |
|---|---|---|
| Validation, all dialects | 30.8% | **17.9%** |
| Saudi | 25.5% | **11.0%** |
| English words recognised (Latin letters) | 0% | **56%** |
