"""Deploy on Modal (GPU, scales to zero when idle).

    pip install modal && modal setup                       # once
    modal secret create hf-token HF_TOKEN=hf_...            # only for private Hugging Face models
    modal deploy deploy/modal_app.py                        # permanent URL
    modal serve deploy/modal_app.py                         # dev URL that stops with Ctrl+C

Settings come from the local .env file (the same variables as .env.example), read at deploy time.
Optional: STT_MODAL_VOLUME=<volume name> mounts that Modal volume at /data, so a model URI like
modal://<volume>/path/model.nemo is read in place.
"""

import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dotenv import dotenv_values
    ENV = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v}
except Exception:
    ENV = {}

GPU = [g.strip() for g in os.getenv("STT_GPU", ENV.get("STT_GPU", "L4,A10G")).split(",")]   # first free wins
VOLUME = os.getenv("STT_MODAL_VOLUME", ENV.get("STT_MODAL_VOLUME", ""))
SECRETS = [modal.Secret.from_name(s) for s in
           [x.strip() for x in os.getenv("STT_MODAL_SECRETS", ENV.get("STT_MODAL_SECRETS", "")).split(",") if x.strip()]]

env = {k: v for k, v in ENV.items() if k.startswith("STT_") and k not in ("STT_API_KEYS",)}
env.update({"PYTHONUNBUFFERED": "1", "STT_DEVICE": "cuda"})
if VOLUME:
    env["STT_MODAL_MOUNTS"] = f"{VOLUME}=/data"
if ENV.get("STT_PROVIDERS_FILE"):
    env["STT_PROVIDERS_FILE"] = "/root/providers.json"

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "build-essential")
    .pip_install("torch", "torchaudio", "Cython", "packaging")
    .pip_install("nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install("nvidia-ml-py")
    # Silero VAD baked in, so a cold start never reaches GitHub
    .run_commands("python -c \"import torch; torch.hub.load('snakers4/silero-vad', 'silero_vad', "
                  "onnx=False, trust_repo=True)\"")
    .env(env)
    .add_local_dir(str(ROOT / "stt_service"), remote_path="/root/stt_service")
)
if ENV.get("STT_PROVIDERS_FILE"):
    image = image.add_local_file(str(ROOT / ENV["STT_PROVIDERS_FILE"]), remote_path="/root/providers.json")

app = modal.App("nemo-streaming-stt")
volumes = {"/data": modal.Volume.from_name(VOLUME)} if VOLUME else {}


@app.function(image=image, gpu=GPU, volumes=volumes, secrets=SECRETS, scaledown_window=300, timeout=3600,
              max_containers=1)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def api():
    from stt_service.main import app as fastapi_app
    return fastapi_app
