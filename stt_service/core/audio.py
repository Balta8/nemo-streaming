"""Audio decoding and conversion. Everything inside the service is 16 kHz mono float32."""

import io
import logging
import shutil
import subprocess

import numpy as np

logger = logging.getLogger(__name__)
SR = 16000


class AudioError(ValueError):
    """The input is not usable audio (shown to the client as a 400)."""


def int16_to_float32(raw: bytes) -> np.ndarray:
    if len(raw) % 2:
        raise AudioError("PCM frames must contain whole 16-bit samples (even number of bytes)")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def resample(x: np.ndarray, src: int, dst: int = SR) -> np.ndarray:
    if src == dst or not len(x):
        return x.astype(np.float32, copy=False)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(src), int(dst))
    return resample_poly(x, dst // g, src // g).astype(np.float32)


def _ffmpeg_decode(data: bytes) -> np.ndarray:
    if not shutil.which("ffmpeg"):
        raise AudioError("unsupported audio format (install ffmpeg for mp3/m4a/mp4/webm)")
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                        "-ar", str(SR), "pipe:1"], input=data, capture_output=True, timeout=600)
    if p.returncode != 0 or not p.stdout:
        raise AudioError(f"could not decode audio: {p.stderr.decode(errors='ignore')[:200]}")
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def decode_file(data: bytes) -> np.ndarray:
    """Any common audio/video file -> 16 kHz mono float32. Raises AudioError on unusable input."""
    if not data:
        raise AudioError("empty file")
    try:
        import soundfile as sf
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        x = resample(x.mean(axis=1), sr)
    except Exception:
        x = _ffmpeg_decode(data)                 # mp3, m4a, mp4, webm, ...
    if not np.isfinite(x).all():
        raise AudioError("audio contains invalid samples")
    return x
