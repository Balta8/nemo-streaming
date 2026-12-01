"""Step 3: can we get Supertonic 3 into trainable PyTorch?

A) yentur/supertonic-v3-pytorch + omeryentur safetensors: per-module parity vs the
   official ONNX on an Arabic sentence (DP, text encoder, one VE step, vocoder, end-to-end).
B) masab009 port_onnx_weights.py with its built-in onnxruntime verification.

Run:  modal run st_parity.py
"""
import modal

app = modal.App("supertonic-ar-parity")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "onnx==1.17.0", "soundfile", "scipy",
                 "safetensors", "torch==2.5.1", "torchaudio==2.5.1")
)

TEXT = "أعلنت وزارة الصحة عن إطلاق حملة توعية جديدة للحد من انتشار الأمراض المزمنة."


def stats(name, a, b):
    import numpy as np
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    corr = float(np.corrcoef(a, b)[0, 1]) if n > 1 else float("nan")
    print(f"  {name:28s} maxdiff={np.abs(a-b).max():.3e} meandiff={np.abs(a-b).mean():.3e} "
          f"range={np.abs(b).max():.3f} corr={corr:.6f}")


@app.function(image=image, volumes={V: vol}, timeout=1800, cpu=8, memory=16384)
def yentur_parity():
    import json
    import sys

    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    torch.set_grad_enabled(False)
    sys.path.insert(0, f"{V}/repos/yentur-v3-pytorch")
    sys.path.insert(0, f"{V}/repos/supertonic/py")
    from helper import load_voice_style, UnicodeProcessor  # official preprocessing
    import supertonic_v3 as s3

    W = f"{V}/hf/omeryentur-v3-pt"
    onnx_dir = f"{V}/hf/supertonic-3/onnx"
    cfg = json.load(open(f"{onnx_dir}/tts.json"))
    SR, BC, CCF, LD = cfg["ae"]["sample_rate"], cfg["ae"]["base_chunk_size"], cfg["ttl"]["chunk_compress_factor"], cfg["ttl"]["latent_dim"]

    # --- build + strict key report ---
    mods = {
        "vocoder": (s3.Vocoder().eval(), "vocoder"),
        "duration_predictor": (s3.DurationPredictor(vocab_size=8322).eval(), "duration_predictor"),
        "text_encoder": (s3.build_text_encoder(), "text_encoder"),
        "vector_estimator": (s3.build_vector_estimator(), "vector_estimator"),
    }
    for name, (m, f) in mods.items():
        sd = load_file(f"{W}/{f}.safetensors")
        res = m.load_state_dict(sd, strict=False)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"[{name}] params={n_params/1e6:.2f}M missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
        if res.missing_keys:
            print("   missing:", res.missing_keys[:12])
        if res.unexpected_keys:
            print("   unexpected:", res.unexpected_keys[:12])
    voc, dp, te, ve = (mods[k][0] for k in ["vocoder", "duration_predictor", "text_encoder", "vector_estimator"])

    sess = {k: ort.InferenceSession(f"{onnx_dir}/{k}.onnx", providers=["CPUExecutionProvider"])
            for k in ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]}
    for k, s in sess.items():
        print(f"  onnx {k}: inputs={[i.name for i in s.get_inputs()]} outputs={[o.name for o in s.get_outputs()]}")

    proc = UnicodeProcessor(f"{onnx_dir}/unicode_indexer.json")
    tids, tm = proc([TEXT], ["ar"])
    style = load_voice_style([f"{V}/hf/supertonic-3/voice_styles/M1.json"])
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x))  # noqa: E731

    print("\n=== module parity (PyTorch vs ONNX), Arabic input")
    d_onnx = sess["duration_predictor"].run(None, {"text_ids": tids, "style_dp": style.dp, "text_mask": tm})[0]
    d_pt = dp(T(tids), T(style.dp), T(tm)).numpy()
    stats("duration_predictor", d_pt, d_onnx)
    print(f"    dur onnx={d_onnx.ravel()} pt={d_pt.ravel()}")

    e_onnx = sess["text_encoder"].run(None, {"text_ids": tids, "style_ttl": style.ttl, "text_mask": tm})[0]
    e_pt = te(T(tids), T(style.ttl), T(tm)).numpy()
    stats("text_encoder", e_pt, e_onnx)

    dur = d_onnx.reshape(-1) / 1.05
    wl = (dur * SR).astype(np.int64)
    cs = BC * CCF
    lln = int((dur.max() * SR + cs - 1) // cs)
    from helper import get_latent_mask
    lm = get_latent_mask(wl, BC, CCF)
    xt0 = (np.random.RandomState(0).randn(1, LD * CCF, lln).astype(np.float32)) * lm

    total = 8
    # one VE step from identical inputs
    feeds = {"noisy_latent": xt0, "text_emb": e_onnx, "style_ttl": style.ttl, "text_mask": tm,
             "latent_mask": lm, "current_step": np.array([0.0], np.float32), "total_step": np.array([float(total)], np.float32)}
    x1_onnx = sess["vector_estimator"].run(None, feeds)[0]
    m = s3.SupertonicV3.__new__(s3.SupertonicV3)
    m.ve = ve
    st = load_file(f"{W}/cfg_tokens.safetensors")
    m.txt_sp, m.skey_sp, m.sval_sp = (st[k].numpy() for k in ["text_special_token", "style_key_special_token", "style_value_special_token"])
    for cfg_rate in (3.0, 0.0):
        m.CFG = cfg_rate
        v = m._vecfg(xt0, e_onnx, style.ttl, lm, tm, 0, total)
        x1_pt = (xt0 + v * (1.0 / total)) * lm
        stats(f"vector_estimator step0 cfg={cfg_rate}", x1_pt, x1_onnx)

    # full ODE in both
    xo = xt0.copy()
    xp = xt0.copy()
    m.CFG = 3.0
    for s in range(total):
        feeds.update({"noisy_latent": xo, "current_step": np.array([float(s)], np.float32)})
        xo = sess["vector_estimator"].run(None, feeds)[0]
        v = m._vecfg(xp, e_onnx, style.ttl, lm, tm, s, total)
        xp = ((xp + v * (1.0 / total)) * lm).astype(np.float32)
    stats("latent after 8 steps", xp, xo)

    w_onnx = sess["vocoder"].run(None, {"latent": xo})[0]
    w_pt = voc(T(xo)).numpy()
    stats("vocoder (same latent)", w_pt, w_onnx)
    w_e2e = voc(T(xp)).numpy()
    stats("end-to-end wav", w_e2e, w_onnx)
    n = int(SR * dur[0])
    sf.write(f"{V}/out/parity_onnx.wav", w_onnx.reshape(-1)[:n], SR)
    sf.write(f"{V}/out/parity_pt.wav", w_e2e.reshape(-1)[:n], SR)
    vol.commit()


@app.function(image=image, volumes={V: vol}, timeout=1800, cpu=8, memory=16384)
def masab_port():
    import os
    import subprocess

    os.makedirs("/tmp/pkg", exist_ok=True)
    if not os.path.exists("/tmp/pkg/training"):
        os.symlink(f"{V}/repos/masab009-training", "/tmp/pkg/training")
    r = subprocess.run(
        ["python", "-m", "training.port_onnx_weights", "--onnx_dir", f"{V}/hf/supertonic-3/onnx",
         "--out_dir", f"{V}/runs/ported", "--voice_style", f"{V}/hf/supertonic-3/voice_styles/M1.json"],
        cwd="/tmp/pkg", capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "/tmp/pkg"},
    )
    print(r.stdout[-6000:])
    print("STDERR:", r.stderr[-3000:])
    vol.commit()


@app.local_entrypoint()
def main():
    a = yentur_parity.spawn()
    b = masab_port.spawn()
    print("\n########## A) yentur ##########")
    try:
        a.get()
    except Exception as e:  # noqa: BLE001
        print("yentur FAILED:", repr(e)[:2000])
    print("\n########## B) masab009 port ##########")
    try:
        b.get()
    except Exception as e:  # noqa: BLE001
        print("masab FAILED:", repr(e)[:2000])
