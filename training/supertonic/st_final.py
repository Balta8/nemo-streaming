"""Final A/B: put the fine-tuned TTL and the fine-tuned vocoder together.

Columns per sentence (same seed):
  stock    : stock Supertonic 3, M1 voice, stock vocoder
  v1       : ft_bot_v1 TTL (padding bug) + stock vocoder         <- what the user heard as robotic/fast
  v2       : --ttl-run TTL (padding fixed) + stock vocoder
  v2+voc   : --ttl-run TTL + fine-tuned vocoder (--voc-run / --voc-step)     <- the candidate
Plus 4 held-out bot clips: real recording vs real latent through stock / fine-tuned vocoder.
Writes ./final_<ttl>_<voc>/index.html.

Run:  modal run st_final.py --ttl-run ft_bot_v2 --voc-run voc_bot_v1 --voc-step 15000
"""
import modal

app = modal.App("supertonic-ar-final")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=1800)
def gen(sents: list, ttl_run: str, ttl_step: int, voc_run: str, voc_step: int, cfg: float = 3.0, steps: int = 8):
    import copy
    import io
    import json

    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    from st_common import ST3, mel_l1_np, _paths

    _paths()
    from helper import get_latent_mask

    torch.set_grad_enabled(False)
    dev = "cuda"

    def load_ttl(run, step):
        st = ST3(dev)
        tag = f"_step{step}" if step else ""
        sd = load_file(f"{V}/runs/{run}/ttl{tag}.safetensors")
        for name, m in (("te", st.te), ("ve", st.ve), ("dp", st.dp)):
            m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
        vs = json.load(open(f"{V}/runs/{run}/voice_style{tag}.json"))
        Tt = lambda d: torch.tensor(d["data"], dtype=torch.float32).reshape(d["dims"]).to(dev)  # noqa: E731
        return st, (Tt(vs["style_ttl"]), Tt(vs["style_dp"]))

    stock = ST3(dev)
    v1, v1_sty = load_ttl("ft_bot_v1", 0)
    v2, v2_sty = load_ttl(ttl_run, ttl_step)
    voc_ft = copy.deepcopy(stock.voc)
    voc_ft.load_state_dict(load_file(f"{V}/runs/{voc_run}/voc_step{voc_step}.safetensors"))
    voc_ft.eval()

    def latent(st, sty, text, seed):
        tids, tm = st.proc([text], ["ar"])
        tids, tm = (torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (tids, tm))
        dur = st.dp(tids, sty[1], tm).reshape(-1).float().cpu().numpy()
        c = dict(tids=tids, tm=tm, emb=st.te(tids, sty[0], tm), sttl=sty[0])
        c["lm"] = torch.from_numpy(get_latent_mask((dur * 44100).astype(np.int64), st.BC, st.CCF)).to(dev)
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(1, 144, c["lm"].shape[-1], device=dev, generator=g) * c["lm"]
        for s in range(steps):
            vc, vu = st.field(x, c, s / steps), st.field(x, c, s / steps, uncond=True)
            x = (x + (vc + cfg * (vc - vu)) / steps) * c["lm"]
        return x[..., : int(c["lm"].sum())]

    files = {}

    def put(name, wav):
        buf = io.BytesIO()
        sf.write(buf, wav, 44100, format="WAV", subtype="PCM_16")
        files[name] = buf.getvalue()

    w = lambda voc, x: voc(x).reshape(-1).float().cpu().numpy()  # noqa: E731
    for i, (_, text) in enumerate(sents):
        put(f"c{i}_stock.wav", w(stock.voc, latent(stock, stock.styles["M1"], text, i)))
        put(f"c{i}_v1.wav", w(stock.voc, latent(v1, v1_sty, text, i)))
        x2 = latent(v2, v2_sty, text, i)
        put(f"c{i}_v2.wav", w(stock.voc, x2))
        put(f"c{i}_v2voc.wav", w(voc_ft, x2))
        print(f"c{i} done", flush=True)
    recs = torch.load(f"{V}/ft/bot_v2.pt", weights_only=False)[-64:][:4]
    vals = []
    for k, r in enumerate(recs):
        real = r["wav"].astype(np.float32) / 32767
        x = r["x1"].float().to(dev)[None]
        a, b = w(stock.voc, x)[: len(real)], w(voc_ft, x)[: len(real)]
        put(f"r{k}_real.wav", real)
        put(f"r{k}_stockvoc.wav", a)
        put(f"r{k}_ftvoc.wav", b)
        vals.append(dict(text=r["text"], stock=round(mel_l1_np(real, a), 3), ft=round(mel_l1_np(real, b), 3)))
    return files, vals


@app.local_entrypoint()
def main(ttl_run: str = "ft_bot_v2", ttl_step: int = 0, voc_run: str = "voc_bot_v1", voc_step: int = 15000):
    import html
    import os

    from st_compare import SENTS, TAGGED  # local only (the container doesn't have st_compare)

    sents = SENTS + TAGGED
    files, vals = gen.remote(sents, ttl_run, ttl_step, voc_run, voc_step)
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"final_{ttl_run}_{voc_run}_{voc_step}")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    au = lambda f: f'<td><audio controls preload="none" src="{f}"></audio></td>'  # noqa: E731
    rows = "".join(f'<tr><td dir="rtl">{html.escape(t)}</td>' + "".join(au(f"c{i}_{c}.wav") for c in ("stock", "v1", "v2", "v2voc"))
                   + "</tr>" for i, (_, t) in enumerate(sents))
    vrows = "".join(f'<tr><td dir="rtl">{html.escape(v["text"][:120])}</td>{au(f"r{k}_real.wav")}{au(f"r{k}_stockvoc.wav")}'
                    f'{au(f"r{k}_ftvoc.wav")}<td>{v["stock"]} → {v["ft"]}</td></tr>' for k, v in enumerate(vals))
    page = ("<!doctype html><meta charset='utf-8'><title>Final comparison</title>"
            "<style>body{font-family:sans-serif;max-width:1500px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;width:100%;margin:10px 0}td,th{border:1px solid #ccc;padding:5px;"
            "font-size:13px;text-align:center}audio{width:100%;min-width:150px}</style>"
            f"<h1>Final comparison — {html.escape(ttl_run)} + {html.escape(voc_run)} @ {voc_step}</h1>"
            "<h2>Generated speech (sentences outside the training data)</h2>"
            "<table><tr><th>sentence</th><th>stock Supertonic</th><th>v1 (previous, robotic/fast)</th>"
            "<th>v2 model + stock vocoder</th><th><b>v2 model + new vocoder</b></th></tr>" + rows + "</table>"
            "<h2>Real bot clips through the vocoder (held out)</h2>"
            "<table><tr><th>text</th><th>real recording</th><th>stock vocoder</th><th>new vocoder</th><th>mel L1</th></tr>"
            + vrows + "</table>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html")
