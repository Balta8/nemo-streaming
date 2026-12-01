"""Why does the fine-tuned model sound robotic / fast? Separates the suspects.

A. ceiling : real bot clip vs the SAME clip as encoder-v2 latent -> official vocoder (what the TTL learned from)
             vs the fine-tuned model saying that text. If the round trip is already robotic, the
             encoder/vocoder is the bottleneck, not the TTL.
B. sampling: a few sentences with CFG {1.5, 2, 3} x steps {8, 16}, plus a slower speed.
C. speed   : predicted vs real duration on the 64 val clips (signed ratio).

Run:  modal run st_diag_ft.py --run ft_bot_v1
"""
import modal

app = modal.App("supertonic-ar-diag-ft")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)
GRID_TEXTS = [
    "تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع.",
    "هلا والله، شلونك؟ الحين أرتب لك الموعد اللي تبيه.",
    "<happy> أهلا وسهلا! <laugh> يسعدني أخدمك اليوم، وش تحتاج؟",
]
SETTINGS = [(1.5, 8, 1.0), (2.0, 8, 1.0), (3.0, 8, 1.0), (1.5, 16, 1.0), (2.0, 16, 1.0), (3.0, 16, 1.0),
            (2.0, 16, 0.9)]


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=1800)
def diag(run: str, data: str = "bot_v2", n_val: int = 64):
    import io
    import json

    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    from st_common import ST3, _paths

    _paths()
    from helper import get_latent_mask

    torch.set_grad_enabled(False)
    dev = "cuda"
    st = ST3(dev)
    sd = load_file(f"{V}/runs/{run}/ttl.safetensors")
    for name, m in (("te", st.te), ("ve", st.ve), ("dp", st.dp)):
        m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
    vs = json.load(open(f"{V}/runs/{run}/voice_style.json"))
    T = lambda d: torch.tensor(d["data"], dtype=torch.float32).reshape(d["dims"]).to(dev)  # noqa: E731
    sttl, sdp = T(vs["style_ttl"]), T(vs["style_dp"])
    recs = torch.load(f"{V}/ft/{data}.pt", weights_only=False)
    val = recs[-n_val:]

    def tok(text):
        tids, tm = st.proc([text], ["ar"])
        return (torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (tids, tm))

    def synth(text, cfg=3.0, steps=8, speed=1.0, seed=0):
        tids, tm = tok(text)
        dur = (st.dp(tids, sdp, tm).reshape(-1) / speed).float().cpu().numpy()
        ctx = dict(tids=tids, tm=tm, emb=st.te(tids, sttl, tm), sttl=sttl)
        ctx["lm"] = torch.from_numpy(get_latent_mask((dur * 44100).astype(np.int64), st.BC, st.CCF)).to(dev)
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(1, 144, ctx["lm"].shape[-1], device=dev, generator=g) * ctx["lm"]
        for s in range(steps):
            vc, vu = st.field(x, ctx, s / steps), st.field(x, ctx, s / steps, uncond=True)
            x = (x + (vc + cfg * (vc - vu)) / steps) * ctx["lm"]
        return st.voc(x[..., : int(ctx["lm"].sum())]).reshape(-1).float().cpu().numpy()

    files = {}

    def put(name, wav):
        buf = io.BytesIO()
        sf.write(buf, wav, 44100, format="WAV", subtype="PCM_16")
        files[name] = buf.getvalue()

    a_rows = []
    for k, r in enumerate(val[:4]):
        put(f"a{k}_real.wav", r["wav"].astype(np.float32) / 32767)
        put(f"a{k}_roundtrip.wav", st.voc(r["x1"].float().to(dev)[None]).reshape(-1).float().cpu().numpy())
        put(f"a{k}_model.wav", synth(r["text"], seed=k))
        a_rows.append(dict(k=k, text=r["text"], id=r["id"]))

    for i, text in enumerate(GRID_TEXTS):
        for j, (cfg, steps, speed) in enumerate(SETTINGS):
            put(f"b{i}_{j}.wav", synth(text, cfg, steps, speed, seed=i))

    ratios = []
    for r in val:
        tids, tm = tok(r["text"])
        ratios.append(float(st.dp(tids, sdp, tm).reshape(-1)[0]) / r["sec"])
    ratios = np.array(ratios)
    speed = dict(mean_pred_over_real=float(ratios.mean()), median=float(np.median(ratios)),
                 share_too_short=float((ratios < 0.95).mean()), share_too_long=float((ratios > 1.05).mean()))
    print("duration", json.dumps(speed), flush=True)
    return a_rows, files, speed


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=900)
def dpcheck(run: str = "ft_bot_v1", data: str = "bot_v2", n_val: int = 64):
    """Same clips, duration predicted one-by-one vs in padded batches of 25 (as in training eval)."""
    import json

    import numpy as np
    import torch
    from safetensors.torch import load_file

    from st_common import ST3

    torch.set_grad_enabled(False)
    dev = "cuda"
    st = ST3(dev)
    stock_dp = {k: v.clone() for k, v in st.dp.state_dict().items()}
    sd = load_file(f"{V}/runs/{run}/ttl.safetensors")
    vs = json.load(open(f"{V}/runs/{run}/voice_style.json"))
    sdp = torch.tensor(vs["style_dp"]["data"]).reshape(vs["style_dp"]["dims"]).to(dev)
    val = torch.load(f"{V}/ft/{data}.pt", weights_only=False)[-n_val:]
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)  # noqa: E731
    sec = np.array([r["sec"] for r in val])
    for label, weights in (("stock dp + M1 style", stock_dp), ("fine-tuned dp + learned style", None)):
        if weights is None:
            st.dp.load_state_dict({k[3:]: v for k, v in sd.items() if k.startswith("dp.")})
            s = sdp
        else:
            s = st.styles["M1"][1]
        single = []
        for r in val:
            tids, tm = st.proc([r["text"]], ["ar"])
            single.append(float(st.dp(T(tids), s, T(tm)).reshape(-1)[0]))
        batched = []
        for i in range(0, len(val), 25):
            rs = val[i:i + 25]
            tids, tm = st.proc([r["text"] for r in rs], ["ar"] * len(rs))
            batched += st.dp(T(tids), s.expand(len(rs), -1, -1), T(tm)).reshape(-1).tolist()
        single, batched = np.array(single), np.array(batched)
        print(f"{label}: pred/real single {np.mean(single / sec):.3f} | batched {np.mean(batched / sec):.3f} | "
              f"max |single-batched|/real {np.max(np.abs(single - batched) / sec):.3f}", flush=True)


@app.local_entrypoint()
def main(run: str = "ft_bot_v1"):
    import html
    import os

    a_rows, files, speed = diag.remote(run)
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"diag_{run}")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    au = lambda f: f'<td><audio controls preload="none" src="{f}"></audio></td>'  # noqa: E731
    a = "".join(f'<tr><td dir="rtl">{html.escape(r["text"][:140])}</td>{au(f"a{r["k"]}_real.wav")}'
                f'{au(f"a{r["k"]}_roundtrip.wav")}{au(f"a{r["k"]}_model.wav")}</tr>' for r in a_rows)
    heads = "".join(f"<th>CFG {c} · {s} steps{' · slower' if sp < 1 else ''}</th>" for c, s, sp in SETTINGS)
    b = "".join(f'<tr><td dir="rtl">{html.escape(t)}</td>' + "".join(au(f"b{i}_{j}.wav") for j in range(len(SETTINGS)))
                + "</tr>" for i, t in enumerate(GRID_TEXTS))
    page = ("<!doctype html><meta charset='utf-8'><title>Fine-tune diagnosis</title>"
            "<style>body{font-family:sans-serif;max-width:1500px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;width:100%;margin:10px 0}td,th{border:1px solid #ccc;padding:5px;"
            "font-size:13px;text-align:center}audio{width:100%;min-width:140px}</style>"
            f"<h1>Why robotic? — {html.escape(run)}</h1>"
            "<h2>A. Is the training target already robotic?</h2>"
            "<p><b>round trip</b> = the real clip → encoder v2 → official vocoder, i.e. exactly what the model learned "
            "to imitate. If it already sounds robotic, the encoder/vocoder is the problem.</p>"
            "<table><tr><th>text</th><th>real bot recording</th><th>round trip (training target)</th>"
            f"<th>fine-tuned model</th></tr>{a}</table>"
            "<h2>B. Generation settings</h2><p>Current default = CFG 3 · 8 steps.</p>"
            f"<table><tr><th>text</th>{heads}</tr>{b}</table>"
            "<h2>C. Speed</h2>"
            f"<p>Predicted ÷ real duration on 64 held-out clips: mean <b>{speed['mean_pred_over_real']:.3f}</b>, "
            f"median {speed['median']:.3f}; too short (&lt;0.95) {speed['share_too_short'] * 100:.0f}%, "
            f"too long (&gt;1.05) {speed['share_too_long'] * 100:.0f}%. Below 1 = the model speaks faster than the bot.</p>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html; duration {speed}")
