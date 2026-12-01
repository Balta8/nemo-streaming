"""Habibi speaks too fast: try speed 1.0 / 0.9 / 0.85 / 0.8 (bot reference), MSA and QTR, nfe 32.
Supertonic (live service) alongside. Writes ./habibi_speed/index.html.     Run:  modal run st_habibi_speed.py"""
import modal

app = modal.App("habibi-speed")
hab = modal.Volume.from_name("habibi-weights")
vol = modal.Volume.from_name("supertonic-ar")
image = modal.Image.debian_slim(python_version="3.11").apt_install("git", "ffmpeg").pip_install("f5-tts", "soundfile", "numpy", "torch", "torchaudio")
SENTS = [
    "مرحبا بك، كيف يمكنني مساعدتك اليوم؟ تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع.",
    "هلا والله، الحين أرتب لك الموعد اللي تبيه، وإذا تحتاج شي ثاني خبرني.",
    "مناطق التملك الحر في قطر محددة بقرار من الهيئة العامة لتنظيم القطاع العقاري، ويحق لغير القطريين تملك العقارات فيها تملكا حرا. "
    "وتشمل هذه المناطق مشاريع سكنية وتجارية متنوعة، مثل اللؤلؤة ولوسيل.",
]
SPEEDS = [1.0, 0.9, 0.85, 0.8]


@app.function(image=image, gpu="A10G", volumes={"/hab": hab, "/vol": vol}, timeout=3600, memory=32768)
def run():
    import io
    import re
    import tempfile

    import numpy as np
    import soundfile as sf
    import torch
    from f5_tts.api import F5TTS

    recs = torch.load("/vol/ft/bot_v2.pt", weights_only=False)
    clean = lambda t: re.sub(r"\s+", " ", re.sub(r"<[a-z-]+>", " ", t)).strip()  # noqa: E731
    r = next(r for r in recs[-64:] + recs if r.get("emotion") is None and not r.get("events") and 4.5 <= r["sec"] <= 10)
    ref = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(ref, r["wav"].astype(np.float32) / 32767, 44100)
    ref_text = clean(r["text"])
    files = {}
    for mname, ck, vo in (("MSA", "/hab/MSA/model_200000.safetensors", "/hab/MSA/vocab.txt"), ("QTR", "/hab/QTR/model_last.pt", "/hab/QTR/vocab.txt")):
        m = F5TTS(model="F5TTS_v1_Base", ckpt_file=ck, vocab_file=vo)
        for i, text in enumerate(SENTS):
            for sp in SPEEDS:
                wav, sr, _ = m.infer(ref_file=ref, ref_text=ref_text, gen_text=text, nfe_step=32, speed=sp, seed=0)
                buf = io.BytesIO(); sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
                files[f"{mname}_s{i}_{sp}.wav"] = buf.getvalue()
                print(mname, i, sp, round(len(wav) / sr, 2), flush=True)
    buf = io.BytesIO(); sf.write(buf, r["wav"].astype(np.float32) / 32767, 44100, format="WAV", subtype="PCM_16")
    files["ref.wav"] = buf.getvalue()
    return files


@app.local_entrypoint()
def main():
    import html
    import json
    import os
    import urllib.request

    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "habibi_speed")
    os.makedirs(d, exist_ok=True)
    for k, v in run.remote().items():
        open(os.path.join(d, k), "wb").write(v)
    url = "https://ahmedbalta10--nemo-streaming-stt-api.us-east.modal.run/v1/tts/speech"
    for i, text in enumerate(SENTS):
        try:
            req = urllib.request.Request(url, data=json.dumps({"text": text, "voice": "bot"}).encode(), headers={"Content-Type": "application/json"})
            open(os.path.join(d, f"supertonic_s{i}.wav"), "wb").write(urllib.request.urlopen(req, timeout=300).read())
        except Exception as e:
            print("supertonic", e)
    au = lambda f: f'<audio controls preload="none" src="{f}"></audio>' if os.path.exists(os.path.join(d, f)) else "—"  # noqa: E731
    rows = []
    for i, text in enumerate(SENTS):
        rows.append(f'<h3 dir="rtl">{html.escape(text)}</h3><table><tr><th>Supertonic (بتاعنا)</th>' +
                    "".join(f"<th>السرعة {sp}</th>" for sp in SPEEDS) + "</tr>")
        for mname, label in (("MSA", "Habibi فصحى"), ("QTR", "Habibi قطري")):
            rows.append(f"<tr><td>{au(f'supertonic_s{i}.wav') if mname == 'MSA' else ''}</td>" +
                        "".join(f"<td><small>{label}</small><br>{au(f'{mname}_s{i}_{sp}.wav')}</td>" for sp in SPEEDS) + "</tr>")
        rows.append("</table>")
    page = ("<!doctype html><html lang='ar' dir='rtl'><meta charset='utf-8'><title>Habibi speed</title><style>body{font-family:'Segoe UI',"
            "Tahoma,sans-serif;max-width:1300px;margin:auto;padding:16px}table{border-collapse:collapse;width:100%;table-layout:fixed;"
            "margin-bottom:26px}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}th{background:#f3f5f5}audio{width:100%}</style>"
            "<h1>سرعة Habibi</h1><p>1.0 = السرعة العادية، وكل ما الرقم يقل الكلام يبطأ. التسجيل المرجعي (صوت الـ bot): "
            + au("ref.wav") + "</p>" + "".join(rows) + "</html>")
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print("->", os.path.join(d, "index.html"))
