"""A/B: the frozen best (/best/<date>) vs a new TTL + vocoder, on sentences outside the training data.

Columns: stock Supertonic | BEST (frozen) | new TTL + best vocoder | NEW (new TTL + new vocoder)
Bottom : held-out bot clips (real) -> best vocoder vs new vocoder.
Writes ./vs_<best>_vs_<ttl>_<voc>/index.html.

Run:  modal run st_vs.py --best 2026-11-27 --ttl-run ft_bot_v3 --ttl-step 9000 --voc-run voc_bot_v2 --voc-step 10000
"""
import modal

app = modal.App("supertonic-ar-vs")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=1800)
def gen(sents: list, best: str, ttl_run: str, ttl_step: int, voc_run: str, voc_step: int, data: str = "bot_v2"):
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

    def load_ttl(ttl_path, style_path):
        st = ST3(dev)
        sd = load_file(ttl_path)
        for name, m in (("te", st.te), ("ve", st.ve), ("dp", st.dp)):
            m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
        vs = json.load(open(style_path))
        Tt = lambda d: torch.tensor(d["data"], dtype=torch.float32).reshape(d["dims"]).to(dev)  # noqa: E731
        return st, (Tt(vs["style_ttl"]), Tt(vs["style_dp"]))

    def load_voc(base, path):
        v = copy.deepcopy(base)
        v.load_state_dict(load_file(path))
        return v.eval()

    stock = ST3(dev)
    b = f"{V}/best/{best}"
    best_ttl, best_sty = load_ttl(f"{b}/ttl.safetensors", f"{b}/voice_style.json")
    best_voc = load_voc(stock.voc, f"{b}/vocoder.safetensors")
    tag = f"_step{ttl_step}" if ttl_step else ""
    new_ttl, new_sty = load_ttl(f"{V}/runs/{ttl_run}/ttl{tag}.safetensors", f"{V}/runs/{ttl_run}/voice_style{tag}.json")
    new_voc = load_voc(stock.voc, f"{V}/runs/{voc_run}/voc_step{voc_step}.safetensors")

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
    for i, (_, text) in enumerate(sents):
        put(f"c{i}_stock.wav", w(stock.voc, latent(stock, stock.styles["M1"], text, i)))
        put(f"c{i}_best.wav", w(best_voc, latent(best_ttl, best_sty, text, i)))
        xn = latent(new_ttl, new_sty, text, i)
        put(f"c{i}_newttl.wav", w(best_voc, xn))
        put(f"c{i}_new.wav", w(new_voc, xn))
        print(f"c{i} done", flush=True)
    recs = torch.load(f"{V}/ft/{data}.pt", weights_only=False)[-64:][:4]
    vals = []
    for k, r in enumerate(recs):
        real = r["wav"].astype(np.float32) / 32767
        x = r["x1"].float().to(dev)[None]
        a, c = w(best_voc, x)[: len(real)], w(new_voc, x)[: len(real)]
        put(f"r{k}_real.wav", real)
        put(f"r{k}_bestvoc.wav", a)
        put(f"r{k}_newvoc.wav", c)
        vals.append(dict(text=r["text"], best=round(mel_l1_np(real, a), 3), new=round(mel_l1_np(real, c), 3)))
    return files, vals


FOCUS_TEST = [   # focus-hour topics, not in any training set
    "موعدك يوم 19/10/2026 الساعة 9:30 صباحا، والمبلغ المطلوب 9,900 ريال.",
    "عندك 10 أيام لتقديم الطلب، والخصم 19% على كل الوحدات.",
    "يحق لغير القطريين التملك في مناطق التملك الحر، مع امتلاك العقار تملكا حرا.",
    "سجل الملكية في التسجيل العقاري خلال 90 يوما من توقيع العقد.",
    "أهلا بك في EBLA، تقدر تربط الـ API من صفحة Settings خلال دقائق.",
    "أبشر، الحين أرتب لك الموعد بالتحديد اللي تبيه.",
]
NUMBERS_PY = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),
                                        "..", "..", "speech_service", "tts", "numbers.py")   # this repo's verbalizer


@app.local_entrypoint()
def main(best: str = "2026-11-27", ttl_run: str = "ft_bot_v3", ttl_step: int = 9000, voc_run: str = "voc_bot_v2",
         voc_step: int = 10000, data: str = "bot_v2", focus: bool = False):
    import html
    import importlib.util
    import os

    from st_compare import SENTS, TAGGED  # local only

    sents = SENTS + TAGGED
    if focus:      # numbers spelled out by the same verbalizer the Speech Studio runs
        spec = importlib.util.spec_from_file_location("nums", NUMBERS_PY)
        nums = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nums)
        sents = sents + [("focus", nums.verbalize(t)) for t in FOCUS_TEST]
    files, vals = gen.remote(sents, best, ttl_run, ttl_step, voc_run, voc_step, data)
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"vs_{best}_vs_{ttl_run}_{ttl_step}_{voc_run}_{voc_step}")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    au = lambda f: f'<td><audio controls preload="none" src="{f}"></audio></td>'  # noqa: E731
    rows = "".join(f'<tr><td dir="rtl">{html.escape(t)}</td>' + "".join(au(f"c{i}_{c}.wav") for c in ("stock", "best", "newttl", "new"))
                   + "</tr>" for i, (_, t) in enumerate(sents))
    vrows = "".join(f'<tr><td dir="rtl">{html.escape(v["text"][:120])}</td>{au(f"r{k}_real.wav")}{au(f"r{k}_bestvoc.wav")}'
                    f'{au(f"r{k}_newvoc.wav")}<td>{v["best"]} → {v["new"]}</td></tr>' for k, v in enumerate(vals))
    page = ("<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>Best vs new</title>"
            "<style>body{font-family:'Segoe UI',Tahoma,sans-serif;max-width:1500px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;width:100%;margin:10px 0}td,th{border:1px solid #ccc;padding:5px;"
            "font-size:13px;text-align:center}audio{width:100%;min-width:150px}</style>"
            f"<h1>الأحسن ({html.escape(best)}) قصاد الجديد ({html.escape(ttl_run)} @ {ttl_step} + "
            f"{html.escape(voc_run)} @ {voc_step})</h1>"
            "<h2>كلام متولّد (جمل مش في داتا التدريب)</h2>"
            "<table><tr><th>الجملة</th><th>Supertonic الأصلي</th><th>الأحسن (الـ bot)</th>"
            "<th>الموديل الجديد + vocoder الأحسن</th><th><b>الجديد: موديل + vocoder</b></th></tr>" + rows + "</table>"
            "<h2>تسجيلات حقيقية من داتا الجديد (متشالة من التدريب) عبر الـ vocoder</h2>"
            "<table><tr><th>النص</th><th>التسجيل الحقيقي</th><th>vocoder الأحسن</th><th>vocoder الجديد</th>"
            "<th>mel L1 (أقل = أقرب)</th></tr>" + vrows + "</table></html>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html")


# ───────────── several models side by side (each: label, ttl, voice_style, vocoder — paths under /vol) ─────────────
@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=3600)
def gen_multi(sents: list, models: list):
    import copy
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
    stock = ST3(dev)
    files = {}

    def put(name, wav):
        buf = io.BytesIO()
        sf.write(buf, wav, 44100, format="WAV", subtype="PCM_16")
        files[name] = buf.getvalue()

    for key, ttl, style, voc in models:
        st = ST3(dev)
        sd = load_file(f"{V}/{ttl}")
        for name, m in (("te", st.te), ("ve", st.ve), ("dp", st.dp)):
            m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
        vs = json.load(open(f"{V}/{style}"))
        Tt = lambda d: torch.tensor(d["data"], dtype=torch.float32).reshape(d["dims"]).to(dev)  # noqa: E731
        sty = (Tt(vs["style_ttl"]), Tt(vs["style_dp"]))
        vocm = copy.deepcopy(stock.voc)
        vocm.load_state_dict(load_file(f"{V}/{voc}"))
        vocm.eval()
        for i, (_, text) in enumerate(sents):
            tids, tm = st.proc([text], ["ar"])
            tids, tm = (torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (tids, tm))
            dur = st.dp(tids, sty[1], tm).reshape(-1).float().cpu().numpy()
            c = dict(tids=tids, tm=tm, emb=st.te(tids, sty[0], tm), sttl=sty[0])
            c["lm"] = torch.from_numpy(get_latent_mask((dur * 44100).astype(np.int64), st.BC, st.CCF)).to(dev)
            g = torch.Generator(device=dev).manual_seed(i)
            x = torch.randn(1, 144, c["lm"].shape[-1], device=dev, generator=g) * c["lm"]
            for s in range(8):
                vc, vu = st.field(x, c, s / 8), st.field(x, c, s / 8, uncond=True)
                x = (x + (vc + 3.0 * (vc - vu)) / 8) * c["lm"]
            x = x[..., : int(c["lm"].sum())]
            put(f"{key}_{i}.wav", vocm(x).reshape(-1).float().clamp(-1, 1).cpu().numpy())
        print(key, "done", flush=True)
        del st
        torch.cuda.empty_cache()
    return files


@app.local_entrypoint()
def multi(spec: str = "", out: str = "compare_1129"):
    """spec: key|label|ttl|style|vocoder;... (paths under /vol)."""
    import html
    import importlib.util
    import os

    from st_compare import SENTS, TAGGED  # local only

    spec_ = importlib.util.spec_from_file_location("nums", NUMBERS_PY)
    nums = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(nums)
    sents = SENTS + TAGGED + [("focus", nums.verbalize(t)) for t in FOCUS_TEST]
    cols = [c.split("|") for c in spec.split(";") if c]
    files = gen_multi.remote(sents, [(k, t, s, v) for k, _l, t, s, v in cols])
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), out)
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    au = lambda f: f'<td><audio controls preload="none" src="{f}"></audio></td>'  # noqa: E731
    rows = "".join(f'<tr><td class="s">{html.escape(t)}</td>' + "".join(au(f"{k}_{i}.wav") for k, *_ in cols) + "</tr>"
                   for i, (_, t) in enumerate(sents))
    page = ("<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>مقارنة الموديلات</title>"
            "<style>body{font-family:'Segoe UI',Tahoma,sans-serif;max-width:1600px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border:1px solid #ccc;padding:6px;font-size:13px}"
            "td.s{width:30%}th{background:#eef4f4;position:sticky;top:0}audio{width:100%}</style>"
            "<h1>مقارنة الموديلات</h1><p>نفس الجمل ونفس الـ seed لكل الموديلات. آخر 6 جمل: أرقام، تملك، EBLA، «أبشر… بالتحديد».</p>"
            "<table><tr><th>الجملة</th>" + "".join(f"<th>{html.escape(l)}</th>" for _k, l, *_ in cols) + "</tr>" + rows + "</table></html>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\index.html")
