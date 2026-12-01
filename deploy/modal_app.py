"""Deploy on Modal (GPU, scales to zero when idle): speech-to-text and text-to-speech in one service.

    pip install modal && modal setup                       # once
    modal secret create hf-token HF_TOKEN=hf_...            # only for private Hugging Face models
    modal deploy deploy/modal_app.py                        # permanent URL
    modal serve deploy/modal_app.py                         # dev URL that stops with Ctrl+C

Settings come from the local .env file (the same variables as .env.example), read at deploy time.
Optional volumes:
  STT_MODAL_VOLUME=<name>   mounted at /data, so a model URI like modal://<name>/path/model.nemo is read in place
  TTS_MODAL_VOLUME=<name>   mounted at /tts: the Supertonic code, stock assets and our fine-tuned weights
                            (paths in TTS_PROVIDERS_FILE are relative to /tts)
"""

import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def _read_env(path: Path) -> dict:
    """KEY=VALUE lines (comments and blanks skipped). No python-dotenv needed in the deploy environment:
    without this, a missing dotenv silently ignored .env and deployed the defaults."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if v:
                out[k.strip()] = v
    return out


ENV = _read_env(ROOT / ".env")
print(f"deploy settings from .env: {sorted(ENV)}")


def cfg(name, default=""):
    return os.getenv(name, ENV.get(name, default))


GPU = [g.strip() for g in cfg("STT_GPU", "L4,A10G").split(",")]   # first free wins
VOLUME = cfg("STT_MODAL_VOLUME")
TTS_VOLUME = cfg("TTS_MODAL_VOLUME")
SECRETS = [modal.Secret.from_name(s) for s in [x.strip() for x in cfg("STT_MODAL_SECRETS").split(",") if x.strip()]]

env = {k: v for k, v in ENV.items() if k.startswith(("STT_", "TTS_")) and k not in ("STT_API_KEYS",)}
env.update({"PYTHONUNBUFFERED": "1", "STT_DEVICE": "cuda"})
if VOLUME:
    env["STT_MODAL_MOUNTS"] = f"{VOLUME}=/data"
if ENV.get("STT_PROVIDERS_FILE"):
    env["STT_PROVIDERS_FILE"] = "/root/providers.json"
if ENV.get("TTS_PROVIDERS_FILE"):
    env["TTS_PROVIDERS_FILE"] = "/root/tts.json"

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "build-essential")
    .pip_install("torch", "torchaudio", "Cython", "packaging")
    .pip_install("nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install("nvidia-ml-py", "safetensors", "onnxruntime")          # TTS: weights + Supertonic's helper
    .pip_install("f5-tts")                                               # TTS: the Habibi (F5-TTS) provider
    # both stacks must import side by side (f5-tts must not have broken NeMo's dependencies)
    .run_commands("python -c \"import nemo.collections.asr, f5_tts.api; print('nemo + f5 ok')\"")
    # Silero VAD baked in, so a cold start never reaches GitHub
    .run_commands("python -c \"import torch; torch.hub.load('snakers4/silero-vad', 'silero_vad', "
                  "onnx=False, trust_repo=True)\"")
    .env(env)
    .add_local_dir(str(ROOT / "speech_service"), remote_path="/root/speech_service")
)
if ENV.get("STT_PROVIDERS_FILE"):
    image = image.add_local_file(str(ROOT / ENV["STT_PROVIDERS_FILE"]), remote_path="/root/providers.json")
if ENV.get("TTS_PROVIDERS_FILE"):
    image = image.add_local_file(str(ROOT / ENV["TTS_PROVIDERS_FILE"]), remote_path="/root/tts.json")

app = modal.App(cfg("MODAL_APP_NAME", "nemo-streaming-stt"))   # kept: the deployed URL stays the same
volumes = {}
if VOLUME:
    volumes["/data"] = modal.Volume.from_name(VOLUME)
if TTS_VOLUME:
    volumes["/tts"] = modal.Volume.from_name(TTS_VOLUME)


@app.function(image=image, gpu=GPU, volumes=volumes, secrets=SECRETS, scaledown_window=300, timeout=3600,
              max_containers=1)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def api():
    from speech_service.main import app as fastapi_app
    return fastapi_app
