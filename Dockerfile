# GPU image for any Docker host with an NVIDIA GPU (nvidia-container-toolkit).
#   docker build -t nemo-streaming .
#   docker run --gpus all -p 8000:8000 --env-file .env nemo-streaming
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip git ffmpeg libsndfile1 build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python3.11 -m pip install --upgrade pip

WORKDIR /app
COPY requirements.txt requirements-gpu.txt ./
RUN python3.11 -m pip install -r requirements-gpu.txt safetensors onnxruntime
RUN python3.11 -c "import torch; torch.hub.load('snakers4/silero-vad', 'silero_vad', onnx=False, trust_repo=True)"

COPY speech_service ./speech_service
COPY config ./config

ENV PYTHONUNBUFFERED=1 STT_DEVICE=cuda
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD python3.11 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python3.11", "-m", "uvicorn", "speech_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
