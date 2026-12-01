"""Evaluate the Habibi bot fine-tune: before vs after vs Supertonic, tags, and cloning (did it survive?).

Models: MSA base (Apache) and fine-tuned checkpoints from volume habibi-bot-ft (/ckpts/bot/model_<N>.pt).
Text goes through the same encoding as training: tags -> private-use chars, Arabic punctuation -> Latin.
Speed 0.9 (the user's pick). Writes ./habibi_eval/index.html (Arabic layout).

Run:  modal run st_habibi_eval.py --steps 4000,10000
"""
import modal

from st_habibi_ft import TAG_CHAR, encode_tags

app = modal.App("habibi-eval")
hab = modal.Volume.from_name("habibi-weights")
vol = modal.Volume.from_name("supertonic-ar")
out = modal.Volume.from_name("habibi-bot-ft")
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git", "ffmpeg")
         .pip_install("f5-tts", "soundfile", "numpy", "torch", "torchaudio").add_local_python_source("st_habibi_ft"))
PLAIN = [
    "مرحبا بك، كيف يمكنني مساعدتك اليوم؟ تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع.",
    "هلا والله، الحين أرتب لك الموعد اللي تبيه، وإذا تحتاج شي ثاني خبرني.",
    "مناطق التملك الحر في قطر محددة بقرار من الهيئة العامة لتنظيم القطاع العقاري، ويحق لغير القطريين تملك العقارات فيها تملكا حرا. "
    "وتشمل هذه المناطق مشاريع سكنية وتجارية متنوعة، مثل اللؤلؤة ولوسيل.",
]
TAGGED = [
    "<happy> أهلا وسهلا! <laugh> يسعدني أخدمك اليوم، وش تحتاج؟",
    "<sad> <sigh> للأسف الطلب تأخر شوي، بس إن شاء الله يوصلك قريب.",
    "<calm> خذ وقتك، <short-pause> وأنا موجود إذا احتجت أي شيء.",
    "تم تأكيد الحجز في لوسيل. <whispering> وبيني وبينك، العرض هذا ما يتكرر.",
]


@app.function(image=image, gpu="A10G", volumes={"/hab": hab, "/vol": vol, "/out": out}, timeout=3600, memory=32768)
def run(steps: list, clone_refs: dict):
    import io
    import re
    import tempfile

    import numpy as np
    import soundfile as sf
    import torch
    from f5_tts.api import F5TTS

    recs = torch.load("/vol/ft/bot_v2.pt", weights_only=False)
    r = next(r for r in recs[-64:] + recs if r.get("emotion") is None and not r.get("events") and 4.5 <= r["sec"] <= 10)
    plain = lambda t: re.sub(r"\s+", " ", re.sub(r"<[a-z-]+>", " ", t)).strip()  # noqa: E731
    refs = {"bot": (r["wav"].astype(np.float32) / 32767, 44100, r["text"])}
    for name, (data, text) in clone_refs.items():
        y, sr = sf.read(io.BytesIO(data), dtype="float32")
        refs[name] = (y[: sr * 12], sr, text)
    paths = {}
    files = {}

    def put(name, wav, sr):
        buf = io.BytesIO(); sf.write(buf, wav, sr, format="WAV", subtype="PCM_16"); files[name] = buf.getvalue()

    for name, (y, sr, text) in refs.items():
        p = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        sf.write(p, y, sr)
        paths[name] = (p, text)
        put(f"ref_{name}.wav", y, sr)

    models = [("base", "/hab/MSA/model_200000.safetensors", "/hab/MSA/vocab.txt", False)] + \
             [(f"ft{s}", f"/out/ckpts/bot/model_{s}.pt" if s != "last" else "/out/ckpts/bot/model_last.pt",
               "/out/data/bot_custom/vocab.txt", True) for s in steps]
    for tag, ck, vocab, is_ft in models:
        m = F5TTS(model="F5TTS_v1_Base", ckpt_file=ck, vocab_file=vocab)

        def say(ref, text, fname):
            p, rt = paths[ref]
            gen = encode_tags(text) if is_ft else encode_tags(plain(text))     # base model: no tags, same punctuation fix
            wav, sr, _ = m.infer(ref_file=p, ref_text=encode_tags(rt) if is_ft else encode_tags(plain(rt)), gen_text=gen,
                                 nfe_step=32, speed=0.9, seed=0)
            put(fname, wav, sr)

        for i, t in enumerate(PLAIN):
            say("bot", t, f"{tag}_plain{i}.wav")
        for i, t in enumerate(TAGGED):
            say("bot", t, f"{tag}_tag{i}.wav")
        for ref in clone_refs:
            for i in (0, 1):
                say(ref, PLAIN[i], f"{tag}_{ref}_{i}.wav")
        print(tag, "done", flush=True)
        del m
        torch.cuda.empty_cache()
    return files


@app.local_entrypoint()
def main(steps: str = "4000,10000"):
    import html
    import json
    import os
    import urllib.request

    here = os.path.dirname(os.path.abspath(__file__))
    ct = os.path.join(here, "clone_test")
    rep = json.load(open(os.path.join(ct, "report.json"), encoding="utf-8"))
    clone_refs = {v: (open(os.path.join(ct, f"{v}_ref.wav"), "rb").read(), rep[v]["ref_text"].replace(" | ", " "))
                  for v in ("clartts_male", "fleurs_female") if v in rep}
    step_list = steps.split(",")
    files = run.remote(step_list, clone_refs)
    d = os.path.join(here, "habibi_eval")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    url = "https://ahmedbalta10--nemo-streaming-stt-api.us-east.modal.run/v1/tts/speech"
    for kind, lst in (("plain", PLAIN), ("tag", TAGGED)):
        for i, t in enumerate(lst):
            try:
                req = urllib.request.Request(url, data=json.dumps({"text": t, "voice": "bot"}).encode(), headers={"Content-Type": "application/json"})
                open(os.path.join(d, f"supertonic_{kind}{i}.wav"), "wb").write(urllib.request.urlopen(req, timeout=300).read())
            except Exception as e:
                print("supertonic", e)

    au = lambda f: f'<audio controls preload="none" src="{f}"></audio>' if os.path.exists(os.path.join(d, f)) else "—"  # noqa: E731
    cols = [("supertonic", "Supertonic (بتاعنا)"), ("base", "Habibi قبل التدريب")] + [(f"ft{s}", f"Habibi بعد التدريب · {s}") for s in step_list]
    head = "".join(f"<th>{c}</th>" for _, c in cols)
    parts = ["<h2>١. الجودة والإيقاع (صوت الـ bot · سرعة 0.9)</h2><table><tr><th>الجملة</th>" + head + "</tr>"]
    for i, t in enumerate(PLAIN):
        parts.append(f'<tr><td class="s">{html.escape(t)}</td>' + "".join(f"<td>{au(f'{k}_plain{i}.wav')}</td>" for k, _ in cols) + "</tr>")
    parts.append("</table><h2>٢. الـ tags (المشاعر والأحداث)</h2><p>Habibi قبل التدريب مايعرفش الـ tags، فاتشالت من نصه.</p><table><tr><th>الجملة</th>" + head + "</tr>")
    for i, t in enumerate(TAGGED):
        parts.append(f'<tr><td class="s">{html.escape(t)}</td>' + "".join(f"<td>{au(f'{k}_tag{i}.wav')}</td>" for k, _ in cols) + "</tr>")
    parts.append("</table><h2>٣. نسخ الصوت: هل لسه شغال بعد التدريب؟</h2>")
    ccols = [c for c in cols if c[0] != "supertonic"]
    for ref, label in (("clartts_male", "راجل — ClArTTS"), ("fleurs_female", "ست — FLEURS")):
        if ref not in clone_refs:
            continue
        parts.append(f'<div class="ref"><b>التسجيل الأصلي: {label}</b><br>{au(f"ref_{ref}.wav")}</div><table><tr><th>الجملة</th>'
                     + "".join(f"<th>{c}</th>" for _, c in ccols) + "</tr>")
        for i in (0, 1):
            parts.append(f'<tr><td class="s">{html.escape(PLAIN[i])}</td>' + "".join(f"<td>{au(f'{k}_{ref}_{i}.wav')}</td>" for k, _ in ccols) + "</tr>")
        parts.append("</table>")
    page = ("<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>Habibi بعد التدريب</title><style>body{font-family:"
            "'Segoe UI',Tahoma,sans-serif;max-width:1400px;margin:auto;padding:16px;line-height:1.7}table{border-collapse:collapse;width:100%;"
            "table-layout:fixed;margin:8px 0 26px}td,th{border:1px solid #ccc;padding:8px;vertical-align:top;font-size:14px}th{background:#f3f5f5}"
            "audio{width:100%}.ref{background:#eef6f6;border:1px solid #cde;padding:10px;margin:10px 0;border-radius:8px}.ref audio{max-width:420px}"
            "</style><h1>Habibi بعد التدريب على داتا الـ bot</h1>" + "".join(parts) + "</html>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print("->", os.path.join(d, "index.html"))
