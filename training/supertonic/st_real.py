"""Step 6b: real Arabic audio for encoder v2 (reconstruction-only loss; no latents needed).

Sources, all resampled to 44.1 kHz int16 and saved to /vol/real/<name>.pt as a list of
dict(wav=int16 array, band=source sample rate, text=str):
  - clartts : MBZUAI/ClArTTS train (classical Arabic, 1 male speaker, 40.1 kHz, ~12 h)
  - fleurs  : google/fleurs ar_eg train (read MSA, many speakers, 16 kHz -> band-limited)
  - bot     : the user's Instinct bot clips, uploaded first with
              modal volume put supertonic-ar <dir> /real/bot_raw
              (the 4 listening-test clips are held out)

Eval clips (ClArTTS test, FLEURS validation, held-out bot clips) never enter these files.

Run:  modal run st_real.py
"""
import modal

app = modal.App("supertonic-ar-real")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"
SR = 44100
EVAL_BOT = {"00001", "00005", "00009", "00011"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "soundfile", "soxr", "pyarrow", "huggingface_hub", "torch==2.5.1")
)


@app.function(image=image, volumes={V: vol}, cpu=8, memory=32768, timeout=3 * 3600)
def prep(sources: str = "clartts,fleurs,bot", min_sec: float = 1.5, max_sec: float = 20.0):
    import glob
    import io
    import os
    import time

    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    import torch
    from huggingface_hub import snapshot_download

    os.makedirs(f"{V}/real", exist_ok=True)
    cache = f"{V}/hf_datasets"

    def to44(y, sr0):
        y = np.asarray(y, dtype=np.float32)
        y = y.mean(1) if y.ndim > 1 else y
        if sr0 != SR:
            y = soxr.resample(y, sr0, SR)
        peak = float(np.abs(y).max()) if len(y) else 0.0
        if peak > 0.99:
            y = y / peak * 0.95
        return (np.clip(y, -1, 1) * 32767).astype(np.int16)

    def ok(y):
        return min_sec <= len(y) / SR <= max_sec

    def save(name, recs):
        hours = sum(len(r["wav"]) for r in recs) / SR / 3600
        torch.save(recs, f"{V}/real/{name}.pt")
        vol.commit()
        print(f"{name}: {len(recs)} clips, {hours:.2f} h -> /vol/real/{name}.pt", flush=True)

    todo = sources.split(",")
    if "clartts" in todo:
        t0 = time.time()
        d = snapshot_download("MBZUAI/ClArTTS", repo_type="dataset", allow_patterns=["data/train-*"], cache_dir=cache)
        recs = []
        for p in sorted(glob.glob(f"{d}/data/train-*.parquet")):
            for b in pq.ParquetFile(p).iter_batches(batch_size=64, columns=["text", "audio", "sampling_rate"]):
                audio, offs = b.column("audio"), None
                offs = audio.offsets.to_numpy()
                vals = audio.values.to_numpy(zero_copy_only=False)
                texts, srs = b.column("text").to_pylist(), b.column("sampling_rate").to_pylist()
                for i in range(len(texts)):
                    y = to44(vals[offs[i]:offs[i + 1]], srs[i])
                    if ok(y):
                        recs.append(dict(wav=y, band=srs[i], text=texts[i]))
            print(f"  {os.path.basename(p)}: {len(recs)} clips so far ({time.time()-t0:.0f}s)", flush=True)
        save("clartts", recs)

    if "fleurs" in todo:
        d = snapshot_download("google/fleurs", repo_type="dataset",
                              allow_patterns=["parquet-data/ar_eg/train-*"], cache_dir=cache)
        recs = []
        for p in sorted(glob.glob(f"{d}/parquet-data/ar_eg/train-*.parquet")):
            for b in pq.ParquetFile(p).iter_batches(batch_size=64, columns=["audio", "raw_transcription"]):
                for a, txt in zip(b.column("audio").to_pylist(), b.column("raw_transcription").to_pylist()):
                    y, sr0 = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
                    y = to44(y, sr0)
                    if ok(y):
                        recs.append(dict(wav=y, band=sr0, text=txt))
        save("fleurs", recs)

    if "bot" in todo:
        recs = []
        for p in sorted(glob.glob(f"{V}/real/bot_raw/*.wav")):
            stem = os.path.basename(p)[:-4]
            if stem in EVAL_BOT or "partial" in stem:
                continue
            y, sr0 = sf.read(p, dtype="float32")
            y = to44(y, sr0)
            if ok(y):
                recs.append(dict(wav=y, band=min(sr0, SR), text=""))
        save("bot", recs)
