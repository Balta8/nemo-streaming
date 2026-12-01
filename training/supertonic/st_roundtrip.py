"""Step 6: listening test for the distilled encoder on REAL Arabic speech.

For each clip:  wav --encoder--> z24 --official stats--> x144 --official vocoder--> wav
with two encoders: blue-codec as released ("before") and our distilled encoder ("after").

Sources
  - ClArTTS test split: classical Arabic, one male speaker, studio audiobook, 40.1 kHz
  - FLEURS ar_eg validation: read MSA, many speakers, 16 kHz (harder: other mics, band-limited)
  - a few clips the user collected from the Instinct bot (48 kHz), sent from this machine

Writes WAVs + mel L1 to /vol/out/roundtrip and downloads them to ./roundtrip_audio with an index.html.

Run:  modal run st_roundtrip.py
"""
import modal

app = modal.App("supertonic-ar-roundtrip")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa", "pyarrow")
    .add_local_python_source("st_common")
)

LOCAL_BOT_DIR = __import__("os").path.join(__import__("os").environ.get("TTS_DATA_DIR", "."), "production-10h", "audio")
LOCAL_BOT_IDS = ["00001", "00005", "00009", "00011"]
SR = 44100
HOPC = 512 * 6


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=3600, memory=32768)
def roundtrip(bot_clips: list, run: str = "enc_distill_v1", n_clar: int = 5, n_fleurs: int = 5):
    import io
    import os

    import librosa
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    from st_common import ST3, mel_l1_np, _paths

    _paths()
    from bluecodec import BlueCodec

    torch.set_grad_enabled(False)
    dev = "cuda"
    out = f"{V}/out/roundtrip"
    os.makedirs(out, exist_ok=True)
    cache = f"{V}/hf_datasets"

    def prep(y, sr0):
        y = np.asarray(y, dtype=np.float32)
        y = y.mean(1) if y.ndim > 1 else y
        if sr0 != SR:
            y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
        peak = np.abs(y).max()
        if peak > 0.99:
            y = y / peak * 0.95
        return y[: len(y) // HOPC * HOPC]

    def pick(rows, n, lo=3.0, hi=12.0):
        keep = [r for r in rows if lo <= len(r[1]) / SR <= hi]
        step = max(1, len(keep) // n)
        return keep[::step][:n]

    clips = []  # (name, wav44k, text)

    p = hf_hub_download("MBZUAI/ClArTTS", "data/test-00000-of-00001.parquet", repo_type="dataset", cache_dir=cache)
    t = pq.read_table(p, columns=["text", "audio", "sampling_rate"]).slice(0, 80).to_pylist()
    rows = [(r["text"], prep(r["audio"], r["sampling_rate"])) for r in t]
    for i, (txt, y) in enumerate(pick([(a, b) for a, b in rows], n_clar)):
        clips.append((f"clartts_{i}", y, txt))

    p = hf_hub_download("google/fleurs", "parquet-data/ar_eg/validation-00000-of-00001.parquet",
                        repo_type="dataset", cache_dir=cache)
    pf = pq.ParquetFile(p)
    print("fleurs schema:", pf.schema_arrow)
    batch = next(pf.iter_batches(batch_size=120)).to_pylist()
    rows, seen = [], set()
    for r in batch:
        a = r["audio"]
        if isinstance(a, dict) and a.get("bytes"):
            y, sr0 = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        elif isinstance(a, dict) and a.get("array") is not None:
            y, sr0 = a["array"], a.get("sampling_rate", 16000)
        else:
            continue
        spk = r.get("id") if r.get("id") is not None else len(rows)
        if spk in seen:   # FLEURS repeats each sentence id with different speakers; keep variety
            continue
        seen.add(spk)
        rows.append((r.get("raw_transcription") or r.get("transcription") or "", prep(y, sr0)))
    for i, (txt, y) in enumerate(pick(rows, n_fleurs)):
        clips.append((f"fleurs_{i}", y, txt))

    for name, data in bot_clips:
        y, sr0 = sf.read(io.BytesIO(data), dtype="float32")
        clips.append((f"bot_{name}", prep(y, sr0), ""))

    st = ST3(dev, voc_only=True)
    codec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device=dev)
    melx = codec.mel_transform.to(dev)
    blue = codec.encoder.eval()
    ours = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device=dev).encoder.eval()
    ours.load_state_dict(load_file(f"{V}/runs/{run}/encoder_best.safetensors"))

    def rt(enc, y):
        w = torch.from_numpy(y).to(dev)[None]
        z = enc(melx(w))[..., : w.shape[-1] // 512]
        return st.voc(st.to_x144(z)).reshape(-1).float().cpu().numpy()[: len(y)]

    results, files = [], {}
    for name, y, txt in clips:
        a, b = rt(blue, y), rt(ours, y)
        res = dict(name=name, sec=round(len(y) / SR, 1), text=txt,
                   before=round(mel_l1_np(y, a), 3), after=round(mel_l1_np(y, b), 3))
        results.append(res)
        print(f"{name:14s} {res['sec']:5.1f}s  melL1 before(blue)={res['before']:.3f}  after(ours)={res['after']:.3f}")
        for tag, wav in (("orig", y), ("before", a), ("after", b)):
            buf = io.BytesIO()
            sf.write(buf, wav, SR, format="WAV", subtype="PCM_16")
            files[f"{name}_{tag}.wav"] = buf.getvalue()
            with open(f"{out}/{name}_{tag}.wav", "wb") as f:
                f.write(files[f"{name}_{tag}.wav"])
    vol.commit()
    return results, files


@app.local_entrypoint()
def main(run: str = "enc_distill_v1"):
    import html
    import json
    import os

    bot = []
    for i in LOCAL_BOT_IDS:
        p = os.path.join(LOCAL_BOT_DIR, f"{i}.wav")
        if os.path.exists(p):
            bot.append((i, open(p, "rb").read()))
    results, files = roundtrip.remote(bot, run)
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "roundtrip_audio")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    json.dump(results, open(os.path.join(d, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    groups = {"clartts": "ClArTTS — classical Arabic, studio, 1 speaker",
              "fleurs": "FLEURS ar_eg — read MSA, many speakers, 16 kHz",
              "bot": "Instinct bot clips (Qatari)"}
    rows = []
    for g, title in groups.items():
        rows.append(f"<h2>{html.escape(title)}</h2>")
        for r in [r for r in results if r["name"].startswith(g)]:
            n = r["name"]
            cells = "".join(f'<td><audio controls preload="none" src="{n}_{t}.wav"></audio></td>'
                            for t in ("orig", "before", "after"))
            rows.append(f'<table><tr><th colspan="3">{n} · {r["sec"]}s · mel L1 before {r["before"]} → after '
                        f'{r["after"]}</th></tr><tr><td>original</td><td>before (blue-codec)</td>'
                        f'<td>after (our encoder)</td></tr><tr>{cells}</tr>'
                        f'<tr><td colspan="3" dir="rtl">{html.escape(r["text"])}</td></tr></table>')
    page = ("<!doctype html><meta charset='utf-8'><title>Encoder round trip</title>"
            "<style>body{font-family:sans-serif;max-width:1100px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;margin:10px 0;width:100%}td,th{border:1px solid #ccc;padding:6px;"
            "text-align:center}audio{width:100%}</style><h1>Encoder round trip on real Arabic speech</h1>"
            "<p>Each clip: original → encoder → official Supertonic vocoder. Lower mel L1 = closer to the "
            "original.</p>" + "".join(rows))
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    b = sum(r["before"] for r in results) / len(results)
    a = sum(r["after"] for r in results) / len(results)
    print(f"\nmean melL1 before={b:.3f} after={a:.3f}  ->  {d}\\index.html")
