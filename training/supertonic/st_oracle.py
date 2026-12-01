"""Diagnostic: is the remaining noise the ENCODER's fault or the frozen official VOCODER's ceiling?

For each listening-test clip (/vol/out/roundtrip/*_orig.wav):
  - v2       : encoder v2 -> official vocoder (what we have)
  - oracle   : start from the v2 latent and optimise the latent itself (Adam) so the official vocoder
               reproduces the clip as well as it can -> the best ANY encoder could do with this vocoder
  - bluefull : blue-codec encoder + blue-codec's OWN decoder (a reference codec, not usable by Supertonic)
If oracle is clean -> the encoder can still improve. If oracle is still noisy -> the vocoder is the ceiling.

Run:  modal run st_oracle.py
"""
import modal

app = modal.App("supertonic-ar-oracle")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)
HOPC = 512 * 6


@app.function(image=image, volumes={V: vol}, gpu="A100", timeout=3600)
def oracle(run: str = "enc_distill_v2", ckpt: str = "encoder_step30000", iters: int = 600, lr: float = 3e-3):
    import glob
    import io
    import os

    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    import torchaudio.functional as AF
    from safetensors.torch import load_file

    from st_common import ST3, MultiResMel, mel_l1_np, _paths

    _paths()
    from bluecodec import BlueCodec

    dev = "cuda"
    st = ST3(dev, voc_only=True)
    codec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device=dev)
    melx = codec.mel_transform.to(dev)
    enc = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device=dev).encoder.eval()
    enc.load_state_dict(load_file(f"{V}/runs/{run}/{ckpt}.safetensors"))
    for p in enc.parameters():
        p.requires_grad_(False)
    mrm = MultiResMel().to(dev)

    def stft_loss(a, b):
        tot = 0.0
        for n in (256, 1024, 4096):
            win = torch.hann_window(n, device=a.device)
            S = lambda s: torch.stft(s, n, n // 4, window=win, return_complex=True).abs().clamp(min=1e-5).log()  # noqa: E731
            tot = tot + F.l1_loss(S(a), S(b))
        return tot / 3

    def bandlimit(y, band=16000):
        return AF.resample(AF.resample(y, 44100, band), band, 44100)[..., : y.shape[-1]]

    out = f"{V}/out/oracle"
    os.makedirs(out, exist_ok=True)
    results, files = [], {}
    for p in sorted(glob.glob(f"{V}/out/roundtrip/*_orig.wav")):
        name = os.path.basename(p)[: -len("_orig.wav")]
        y, _ = sf.read(p, dtype="float32")
        y = y[: len(y) // HOPC * HOPC]
        w = torch.from_numpy(y).to(dev)[None]
        lim = name.startswith("fleurs")
        with torch.no_grad():
            x0 = st.to_x144(enc(melx(w))[..., : w.shape[-1] // 512])
            v2 = st.voc(x0).reshape(1, -1)[..., : w.shape[-1]]
            z24 = codec.encode(w)
            bl = codec.decode(z24).reshape(1, -1)[..., : w.shape[-1]]
        x = x0.clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=lr)
        for _ in range(iters):
            yh = st.voc(x).reshape(1, -1)[..., : w.shape[-1]]
            if lim:
                yh = bandlimit(yh)
            loss = mrm(yh, w) + 0.5 * stft_loss(yh, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            orc = st.voc(x).reshape(1, -1)[..., : w.shape[-1]]
            drift = float((x - x0).norm() / x0.norm())
        wavs = {"v2": v2, "oracle": orc, "bluefull": bl}
        res = dict(name=name, latent_drift=round(drift, 3))
        for k, t in wavs.items():
            a = (bandlimit(t) if lim else t).reshape(-1).float().cpu().numpy()
            res[k] = round(mel_l1_np(y, a), 3)
            buf = io.BytesIO()
            sf.write(buf, a, 44100, format="WAV", subtype="PCM_16")
            files[f"{name}_{k}.wav"] = buf.getvalue()
            open(f"{out}/{name}_{k}.wav", "wb").write(files[f"{name}_{k}.wav"])
        results.append(res)
        print(res, flush=True)
    vol.commit()
    return results, files


@app.local_entrypoint()
def main():
    import html
    import json
    import os
    import shutil

    here = os.path.dirname(os.path.abspath(__file__))
    results, files = oracle.remote()
    d = os.path.join(here, "listen_oracle")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    rt = json.load(open(os.path.join(here, "roundtrip_audio", "results.json"), encoding="utf-8"))
    texts = {r["name"]: r["text"] for r in rt}
    for r in results:
        for t in ("orig", "before"):
            shutil.copy(os.path.join(here, "roundtrip_audio", f"{r['name']}_{t}.wav"), os.path.join(d, f"{r['name']}_{t}.wav"))
    cols = [("orig", "original"), ("before", "before (blue enc → official voc)"), ("v2", "v2 → official voc"),
            ("oracle", "ORACLE: best latent → official voc"), ("bluefull", "blue enc → blue's own decoder")]
    body = []
    for r in results:
        n = r["name"]
        head = "".join(f"<th>{html.escape(c)}</th>" for _, c in cols)
        cells = "".join(f'<td><audio controls preload="none" src="{n}_{t}.wav"></audio></td>' for t, _ in cols)
        nums = f'mel L1: v2 {r["v2"]} · oracle {r["oracle"]} · blue-own {r["bluefull"]}'
        body.append(f'<table><tr><th colspan="{len(cols)}">{n} · {nums}</th></tr><tr>{head}</tr><tr>{cells}</tr>'
                    f'<tr><td colspan="{len(cols)}" dir="rtl">{html.escape(texts.get(n, ""))}</td></tr></table>')
    page = ("<!doctype html><meta charset='utf-8'><title>Noise diagnosis</title>"
            "<style>body{font-family:sans-serif;max-width:1400px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;margin:10px 0;width:100%}td,th{border:1px solid #ccc;padding:5px;"
            "text-align:center;font-size:13px}audio{width:100%;min-width:150px}</style>"
            "<h1>Where does the noise come from?</h1><p>If <b>ORACLE</b> is clean, the encoder can still improve. "
            "If ORACLE is still noisy, the official vocoder is the ceiling and needs fine-tuning.</p>" + "".join(body))
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html")
