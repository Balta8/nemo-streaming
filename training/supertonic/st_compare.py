"""Before vs after a fine-tune, on sentences OUTSIDE the training data.

before : stock Supertonic 3 with the M1 voice
after  : the fine-tuned TTL (/vol/runs/<run>/ttl.safetensors) with its learned voice (voice_style.json)
Both decoded with the official vocoder, 8 steps, CFG 3, same seeds. Writes ./compare_<run>/index.html.

Run:  modal run st_compare.py --run ft_pilot_clartts
"""
import modal

app = modal.App("supertonic-ar-compare")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)

SENTS = [
    # from the user's customer-service text set (batch-10h.jsonl, MSA rows)
    ("dataset", "أكيد، الحجز في مشيرب تم بنجاح."),
    ("dataset", "الشقة متاحة الآن في الحي المطلوب وتشمل كافة الخدمات."),
    ("dataset", "العقار متاح في موقع مميز وواسع، والأسعار مناسبة حسب السوق الحالي."),
    ("dataset", "يمكن التوصيل لمنطقة سيلين خلال نصف ساعة، والخدمة متوفرة لمختلف المناطق القطرية."),
    ("dataset", "تقدر تستخدم الإعدادات في التطبيق إذا واجهتك أي مشاكل."),
    # new modern MSA
    ("new", "مرحبا بك، كيف يمكنني مساعدتك اليوم؟"),
    ("new", "تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع."),
    ("new", "نعتذر عن التأخير، فريقنا يعمل الآن على حل المشكلة في أسرع وقت ممكن."),
    ("new", "رقم طلبك هو خمسة، سبعة، اثنان، تسعة. هل تحتاج إلى أي شيء آخر؟"),
    ("new", "يسعدني أن أخبرك بأن الدكتورة سارة متاحة يوم الأحد الساعة العاشرة صباحا."),
]
TAGGED = [  # added with --tags (bot fine-tunes); same tag names as train_text
    ("tags", "<happy> أهلا وسهلا! <laugh> يسعدني أخدمك اليوم، وش تحتاج؟"),
    ("tags", "<sad> <sigh> للأسف الطلب تأخر شوي، بس إن شاء الله يوصلك قريب."),
    ("tags", "<calm> خذ وقتك، <short-pause> وأنا موجود إذا احتجت أي شيء."),
    ("tags", "<angry> لو سمحت، لازم نلتزم بالموعد المحدد، <breath> ما نقدر نأجله مرة ثانية."),
    ("tags", "تم تأكيد الحجز في لوسيل. <whispering> وبيني وبينك، العرض هذا ما يتكرر."),
    ("qatari", "هلا والله، شلونك؟ الحين أرتب لك الموعد اللي تبيه."),
    ("mixed", "تم تأكيد طلبك. الحين تقدر تتابعه من صفحة Order Tracking في التطبيق."),
]


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=1800)
def gen(ft_run: str, voice: str = "M1", sents: list = None):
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
    stock, ft = ST3(dev), ST3(dev)
    sd = load_file(f"{V}/runs/{ft_run}/ttl.safetensors")
    for name, m in (("te", ft.te), ("ve", ft.ve), ("dp", ft.dp)):
        m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
    vs = json.load(open(f"{V}/runs/{ft_run}/voice_style.json"))
    T = lambda d: torch.tensor(d["data"], dtype=torch.float32).reshape(d["dims"]).to(dev)  # noqa: E731
    ft_style = (T(vs["style_ttl"]), T(vs["style_dp"]))

    def synth(st, s_ttl, s_dp, text, seed):
        tids, tm = st.proc([text], ["ar"])
        tids, tm = (torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (tids, tm))
        dur = st.dp(tids, s_dp, tm).reshape(-1).float().cpu().numpy()
        ctx = dict(tids=tids, tm=tm, emb=st.te(tids, s_ttl, tm), sttl=s_ttl)
        ctx["lm"] = torch.from_numpy(get_latent_mask((dur * 44100).astype(np.int64), st.BC, st.CCF)).to(dev)
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(1, 144, ctx["lm"].shape[-1], device=dev, generator=g) * ctx["lm"]
        for s in range(8):
            vc, vu = st.field(x, ctx, s / 8), st.field(x, ctx, s / 8, uncond=True)
            x = (x + (vc + 3.0 * (vc - vu)) / 8) * ctx["lm"]
        return st.voc(x[..., : int(ctx["lm"].sum())]).reshape(-1).float().cpu().numpy()

    files = {}
    for i, (_, text) in enumerate(sents or SENTS):
        for tag, st, sty in (("before", stock, stock.styles[voice]), ("after", ft, ft_style)):
            wav = synth(st, sty[0], sty[1], text, seed=i)
            buf = io.BytesIO()
            sf.write(buf, wav, 44100, format="WAV", subtype="PCM_16")
            files[f"c{i}_{tag}.wav"] = buf.getvalue()
        print(f"c{i} done", flush=True)
    return files


@app.local_entrypoint()
def main(run: str = "ft_pilot_clartts", voice: str = "M1", tags: bool = False):
    import html
    import os

    sents = SENTS + (TAGGED if tags else [])
    files = gen.remote(run, voice, sents)
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"compare_{run}")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    body = []
    labels = {"dataset": "from your dataset", "new": "new sentence", "tags": "expression tags",
              "qatari": "Qatari", "mixed": "Arabic + English"}
    for i, (src, text) in enumerate(sents):
        cells = "".join(f'<td><audio controls preload="none" src="c{i}_{t}.wav"></audio></td>' for t in ("before", "after"))
        label = labels[src]
        body.append(f'<tr><td dir="rtl">{html.escape(text)}<br><small>{label}</small></td>{cells}</tr>')
    page = ("<!doctype html><meta charset='utf-8'><title>Before vs after fine-tune</title>"
            "<style>body{font-family:sans-serif;max-width:1100px;margin:auto;padding:16px}"
            "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px}"
            "audio{width:100%;min-width:220px}</style>"
            f"<h1>Before vs after fine-tune — {html.escape(run)}</h1>"
            "<p>Sentences outside the training data. Before = stock Supertonic 3 (M1 voice); "
            "after = fine-tuned model with its learned voice. Same seed per row.</p>"
            "<table><tr><th>sentence</th><th>before</th><th>after</th></tr>" + "".join(body) + "</table>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html")
