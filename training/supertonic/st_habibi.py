"""Habibi-TTS (F5-TTS) vs our Supertonic: quality, voice cloning, emotion-by-reference, stability, speed.

Models (volume habibi-weights, the user's earlier work):
  MSA : SWivid Habibi-TTS Specialized/MSA (Apache 2.0)            MSA/model_200000.safetensors
  QTR : the user's fine-tune of MSA on Qatari data                QTR/model_last.pt
Reference voices (prompt = audio + its text; F5 copies voice AND speaking style of the prompt):
  bot_neutral / bot_happy / bot_sad : held-out bot clips from /vol/ft/bot_v2.pt (tags stripped from the text)
  clartts_male, fleurs_female      : same references as the Supertonic cloning test (clone_test/)
Each: 5 sentences (incl. a long one), nfe 32; plus timing at nfe 16. Supertonic (live service, bot voice) for
comparison. Writes ./habibi_test/index.html.

Run:  modal run st_habibi.py
"""
import modal

app = modal.App("habibi-compare")
hab = modal.Volume.from_name("habibi-weights")
vol = modal.Volume.from_name("supertonic-ar")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("f5-tts", "soundfile", "numpy", "torch", "torchaudio")
)
SENTS = [
    ("msa", "مرحبا بك، كيف يمكنني مساعدتك اليوم؟"),
    ("msa", "تم تأكيد طلبك بنجاح، وسيصلك إشعار عند خروج الشحنة من المستودع."),
    ("qatari", "هلا والله، الحين أرتب لك الموعد اللي تبيه، وإذا تحتاج شي ثاني خبرني."),
    ("list", "يسمح لغير القطريين بتملك العقارات في المناطق التالية: منطقة القصار، والدفنة، وعنيزة، واللؤلؤة، ولوسيل، والخرايج، وجبل ثعيلب."),
    ("long", "مناطق التملك الحر في قطر محددة بقرار من الهيئة العامة لتنظيم القطاع العقاري، ويحق لغير القطريين تملك العقارات فيها "
             "تملكا حرا. وتشمل هذه المناطق مشاريع سكنية وتجارية متنوعة، مثل اللؤلؤة ولوسيل، وتتميز بخدمات متكاملة وبنية تحتية حديثة. "
             "وإذا كنت مهتما بالاستثمار، يمكنك التواصل مع فريقنا لمعرفة التفاصيل والأسعار الحالية."),
]


@app.function(image=image, gpu="A10G", volumes={"/hab": hab, "/vol": vol}, timeout=3600, memory=32768)
def compare(clone_refs: dict):
    import io
    import re
    import tempfile
    import time

    import numpy as np
    import soundfile as sf
    import torch
    from f5_tts.api import F5TTS

    torch.set_float32_matmul_precision("high")
    recs = torch.load("/vol/ft/bot_v2.pt", weights_only=False)
    clean = lambda t: re.sub(r"\s+", " ", re.sub(r"<[a-z-]+>", " ", t)).strip()  # noqa: E731

    def pick(emo):
        for pool in (recs[-64:], recs):
            c = [r for r in pool if r.get("emotion") == emo and not r.get("events") and 4.5 <= r["sec"] <= 10]
            if c:
                return c[0]["wav"].astype(np.float32) / 32767, 44100, clean(c[0]["text"])
        raise RuntimeError(f"no reference clip for {emo}")

    refs = {"bot_neutral": pick(None), "bot_happy": pick("happy"), "bot_sad": pick("sad")}
    for name, (data, text) in clone_refs.items():
        y, sr = sf.read(io.BytesIO(data), dtype="float32")
        refs[name] = (y[: sr * 12], sr, text)

    ref_paths, ref_meta = {}, {}
    for name, (y, sr, text) in refs.items():
        f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(f.name, y, sr)
        ref_paths[name] = f.name
        ref_meta[name] = dict(text=text, sec=round(len(y) / sr, 1))

    files, timing = {}, []

    def put(name, wav, sr):
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        files[name] = buf.getvalue()

    for name, path in ref_paths.items():
        y, sr = sf.read(path, dtype="float32")
        put(f"ref_{name}.wav", y, sr)

    models = {"MSA": ("/hab/MSA/model_200000.safetensors", "/hab/MSA/vocab.txt"),
              "QTR": ("/hab/QTR/model_last.pt", "/hab/QTR/vocab.txt")}
    plan = [("bot_neutral", i) for i in range(len(SENTS))] + [("bot_happy", 0), ("bot_happy", 2), ("bot_sad", 1), ("bot_sad", 2)] \
        + [(r, i) for r in clone_refs for i in (0, 2, 4)]
    for mname, (ckpt, vocab) in models.items():
        m = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt, vocab_file=vocab)
        m.infer(ref_file=ref_paths["bot_neutral"], ref_text=ref_meta["bot_neutral"]["text"], gen_text="أهلا وسهلا.", seed=0)
        for rname, i in plan:
            text = SENTS[i][1]
            for nfe in (32, 16):
                if nfe == 16 and rname != "bot_neutral":
                    continue
                torch.cuda.synchronize(); t0 = time.perf_counter()
                wav, sr, _ = m.infer(ref_file=ref_paths[rname], ref_text=ref_meta[rname]["text"], gen_text=text,
                                     nfe_step=nfe, seed=0, remove_silence=False)
                torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
                timing.append(dict(model=mname, ref=rname, sent=i, nfe=nfe, ms=round(ms), audio_s=round(len(wav) / sr, 2),
                                   rtf=round(ms / 1000 / (len(wav) / sr), 3)))
                put(f"{mname}_{rname}_s{i}_n{nfe}.wav", wav, sr)
                print(timing[-1], flush=True)
        del m
        torch.cuda.empty_cache()
    return files, timing, ref_meta


@app.local_entrypoint()
def main():
    import html
    import json
    import os
    import urllib.request

    here = os.path.dirname(os.path.abspath(__file__))
    ct = os.path.join(here, "clone_test")
    rep = json.load(open(os.path.join(ct, "report.json"), encoding="utf-8"))
    clone_refs = {}
    for v in ("clartts_male", "fleurs_female"):
        if v in rep:
            clone_refs[v] = (open(os.path.join(ct, f"{v}_ref.wav"), "rb").read(), rep[v]["ref_text"].replace(" | ", " "))
    files, timing, ref_meta = compare.remote(clone_refs)

    d = os.path.join(here, "habibi_test")
    os.makedirs(d, exist_ok=True)
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v)
    url = "https://ahmedbalta10--nemo-streaming-stt-api.us-east.modal.run/v1/tts/speech"
    for i, (_, text) in enumerate(SENTS):                 # Supertonic (live service, bot voice) for comparison
        try:
            req = urllib.request.Request(url, data=json.dumps({"text": text, "voice": "bot"}).encode(),
                                         headers={"Content-Type": "application/json"})
            open(os.path.join(d, f"supertonic_s{i}.wav"), "wb").write(urllib.request.urlopen(req, timeout=300).read())
        except Exception as e:
            print("supertonic", i, e)
    json.dump(timing, open(os.path.join(d, "timing.json"), "w"), indent=1)

    au = lambda f: f'<td><audio controls preload="none" src="{f}"></audio></td>' if os.path.exists(os.path.join(d, f)) else "<td>—</td>"  # noqa: E731
    T = {(t["model"], t["ref"], t["sent"], t["nfe"]): t for t in timing}
    sec = []
    sec.append("<h2>1. Bot voice (neutral reference) — vs our Supertonic</h2><table><tr><th>sentence</th><th>Supertonic (ours)</th>"
               "<th>Habibi MSA</th><th>Habibi QTR (your fine-tune)</th><th>QTR · 16 steps (faster)</th></tr>")
    for i, (_, t) in enumerate(SENTS):
        sec.append(f'<tr><td dir="rtl">{html.escape(t)}</td>{au(f"supertonic_s{i}.wav")}{au(f"MSA_bot_neutral_s{i}_n32.wav")}'
                   f'{au(f"QTR_bot_neutral_s{i}_n32.wav")}{au(f"QTR_bot_neutral_s{i}_n16.wav")}</tr>')
    sec.append("</table>")
    sec.append("<h2>2. Emotion from the reference clip (no tags)</h2><table><tr><th>reference</th><th>sentence</th><th>MSA</th><th>QTR</th></tr>")
    for r, i in (("bot_happy", 0), ("bot_happy", 2), ("bot_sad", 1), ("bot_sad", 2)):
        sec.append(f'<tr><td>{r} {au(f"ref_{r}.wav")}</td><td dir="rtl">{html.escape(SENTS[i][1])}</td>{au(f"MSA_{r}_s{i}_n32.wav")}{au(f"QTR_{r}_s{i}_n32.wav")}</tr>')
    sec.append("</table><h2>3. Voice cloning (same references as the Supertonic test)</h2><table><tr><th>reference</th><th>sentence</th><th>MSA</th><th>QTR</th></tr>")
    for r in clone_refs:
        for i in (0, 2, 4):
            sec.append(f'<tr><td>{r} {au(f"ref_{r}.wav")}</td><td dir="rtl">{html.escape(SENTS[i][1][:90])}</td>{au(f"MSA_{r}_s{i}_n32.wav")}{au(f"QTR_{r}_s{i}_n32.wav")}</tr>')
    sec.append("</table><h2>4. Speed (A10G)</h2><table><tr><th>model</th><th>steps</th><th>avg ms per sentence</th><th>avg RTF</th></tr>")
    for mname in ("MSA", "QTR"):
        for nfe in (32, 16):
            ts = [t for t in timing if t["model"] == mname and t["nfe"] == nfe]
            if ts:
                sec.append(f"<tr><td>{mname}</td><td>{nfe}</td><td>{sum(t['ms'] for t in ts) / len(ts):.0f}</td>"
                           f"<td>{sum(t['rtf'] for t in ts) / len(ts):.3f}</td></tr>")
    sec.append("</table>")
    page = ("<!doctype html><meta charset='utf-8'><title>Habibi vs Supertonic</title><style>body{font-family:sans-serif;"
            "max-width:1300px;margin:auto;padding:16px}table{border-collapse:collapse;width:100%;margin:8px 0 24px}td,th{border:1px solid #ccc;"
            "padding:6px;font-size:13px}audio{width:100%;min-width:170px}</style><h1>Habibi-TTS (F5) vs Supertonic</h1>" + "".join(sec))
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(page)
    print(f"{len(files)} wavs -> {d}\\index.html")
