"""Do the stock preset voices still work on our fine-tuned model?

For presets M1, M3, F1, F3 and 3 sentences:
  stock    : stock TTL + stock vocoder
  ft       : our TTL (/best/2026-11-27) + our vocoder
  ft_stock : our TTL + stock vocoder
Writes ./presets_test/index.html.     Run:  modal run st_presets.py
"""
import modal

app = modal.App("supertonic-ar-presets")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)
TEST = [
    "مرحبا بك، كيف يمكنني مساعدتك اليوم؟",
    "تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع.",
    "<happy> هلا والله! <laugh> الحين أرتب لك الموعد اللي تبيه.",
]
PRESETS = ["M1", "M3", "F1", "F3"]


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=1800)
def gen():
    import copy
    import io

    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    from st_common import ST3, _paths

    _paths()
    from helper import get_latent_mask

    torch.set_grad_enabled(False)
    dev = "cuda"
    stock, ft = ST3(dev), ST3(dev)
    sd = load_file(f"{V}/best/2026-11-27/ttl.safetensors")
    for name, m in (("te", ft.te), ("ve", ft.ve), ("dp", ft.dp)):
        m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
    ft_voc = copy.deepcopy(stock.voc)
    ft_voc.load_state_dict(load_file(f"{V}/best/2026-11-27/vocoder.safetensors"))

    def latent(st, sty, text, seed):
        tids, tm = st.proc([text], ["ar"])
        tids, tm = (torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (tids, tm))
        dur = st.dp(tids, sty[1], tm).reshape(-1).float().cpu().numpy()
        c = dict(tids=tids, tm=tm, emb=st.te(tids, sty[0], tm), sttl=sty[0])
        c["lm"] = torch.from_numpy(get_latent_mask((dur * 44100).astype(np.int64), st.BC, st.CCF)).to(dev)
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(1, 144, c["lm"].shape[-1], device=dev, generator=g) * c["lm"]
        for s in range(8):
            vc, vu = st.field(x, c, s / 8), st.field(x, c, s / 8, uncond=True)
            x = (x + (vc + 3.0 * (vc - vu)) / 8) * c["lm"]
        return x[..., : int(c["lm"].sum())]

    files = {}

    def put(name, wav):
        buf = io.BytesIO()
        sf.write(buf, wav, 44100, format="WAV", subtype="PCM_16")
        files[name] = buf.getvalue()

    w = lambda voc, x: voc(x).reshape(-1).float().cpu().numpy()  # noqa: E731
    for p in PRESETS:
        sty = stock.styles[p]
        for i, text in enumerate(TEST):
            put(f"{p}_s{i}_stock.wav", w(stock.voc, latent(stock, sty, text, i)))
            x = latent(ft, sty, text, i)
            put(f"{p}_s{i}_ft.wav", w(ft_voc, x))
            put(f"{p}_s{i}_ftstock.wav", w(stock.voc, x))
    return files


@app.local_entrypoint()
def main():
    import html
    import os

    files = gen.remote()
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets_test")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    au = lambda f: f'<td><audio controls preload="none" src="{f}"></audio></td>'  # noqa: E731
    body = "".join(
        f"<h2>{p}</h2><table><tr><th>sentence</th><th>stock model + stock vocoder</th><th>our model + our vocoder</th>"
        f"<th>our model + stock vocoder</th></tr>" + "".join(
            f'<tr><td dir="rtl">{html.escape(t)}</td>{au(f"{p}_s{i}_stock.wav")}{au(f"{p}_s{i}_ft.wav")}{au(f"{p}_s{i}_ftstock.wav")}</tr>'
            for i, t in enumerate(TEST)) + "</table>" for p in PRESETS)
    page = ("<!doctype html><meta charset='utf-8'><title>Preset voices test</title><style>body{font-family:sans-serif;"
            "max-width:1200px;margin:auto;padding:16px}table{border-collapse:collapse;width:100%;margin:8px 0 22px}td,th"
            "{border:1px solid #ccc;padding:6px;font-size:13px}audio{width:100%;min-width:180px}</style>"
            "<h1>Do the preset voices survive our fine-tune?</h1>" + body)
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html")
