"""GPU smoke test of the real Supertonic TTS providers, without deploying the service.

Loads config/tts.example.json against the Modal volume (mounted at /tts), runs the same plan() + speak() path the
API uses for every model and voice, prints per-chunk timings, and saves the audio to ./smoke_tts/ to listen to.

    modal run deploy/smoke_tts.py                       # volume: TTS_MODAL_VOLUME or supertonic-ar
"""

import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VOLUME = os.getenv("TTS_MODAL_VOLUME", "supertonic-ar")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install("torch==2.5.1", "numpy<2.3", "safetensors", "onnxruntime==1.20.1")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"TTS_PROVIDERS_FILE": "/root/tts.json", "STT_PROVIDERS_FILE": "/root/providers.dummy.json",
          "STT_DEVICE": "cuda", "PYTHONUNBUFFERED": "1"})
    .add_local_file(str(ROOT / "config" / "tts.example.json"), "/root/tts.json")
    .add_local_file(str(ROOT / "config" / "providers.dummy.json"), "/root/providers.dummy.json")
    .add_local_dir(str(ROOT / "speech_service"), remote_path="/root/speech_service")
)
app = modal.App("speech-studio-tts-smoke")

SENTENCES = [
    ("happy", "أهلا وسهلا! <laugh> يسعدني أخدمك اليوم. طلبك وصل لوسيل قبل الموعد، والحين تقدر تتابعه من صفحة Order Tracking في التطبيق."),
    (None, "مرحبا بك، كيف يمكنني مساعدتك اليوم؟ تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع."),
]


@app.function(image=image, gpu="L4", volumes={"/tts": modal.Volume.from_name(VOLUME)}, timeout=1800)
def smoke():
    import asyncio
    import io

    import numpy as np
    import soundfile as sf

    from speech_service.tts.registry import tts_registry
    from speech_service.tts.service import plan, speak
    from speech_service.tts.types import SpeechRequest

    tts_registry.configure()
    out, report = {}, []

    async def run():
        for p in tts_registry.all():
            prov = tts_registry.get(p.id)
            for v in prov.voices():
                for k, (emo, text) in enumerate(SENTENCES):
                    pl = plan(SpeechRequest(text=text, provider=p.id, voice=v.id, emotion=emo, seed=k), prov)
                    parts, rows = [], []

                    async def on_chunk(s, pcm):
                        parts.append(pcm)
                        rows.append(s)
                    stats = await speak(prov, pl, on_chunk)
                    buf = io.BytesIO()
                    sf.write(buf, np.frombuffer(b"".join(parts), np.int16), pl.sample_rate, format="WAV")
                    out[f"{p.id}_{v.id}_{k}.wav"] = buf.getvalue()
                    report.append(f"{p.id:10s} {v.id:4s} #{k}: first chunk {stats.first_chunk_ms:6.0f} ms | "
                                  f"{stats.audio_s:5.2f} s audio | rtf {stats.rtf:.3f} | chunks "
                                  + " ".join(f"[{r.gen_ms:.0f}+{r.vocoder_ms:.0f}ms q{r.queue_ms:.0f}]" for r in rows))
    asyncio.run(run())
    return report, out, {p.id: p.details() for p in tts_registry.all()}


@app.local_entrypoint()
def main():
    report, files, details = smoke.remote()
    d = ROOT / "smoke_tts"
    d.mkdir(exist_ok=True)
    for k, v in files.items():
        (d / k).write_bytes(v)
    print("\n".join(report))
    print(details)
    print(f"{len(files)} wavs -> {d}")
