"""Step 2: baseline of the official Supertonic 3 ONNX on Arabic (MSA +/- tashkeel, Qatari).

Synthesizes test sentences with the official helper.py, transcribes them with
Whisper-large-v3 and reports CER. Audio + results go to /vol/out/baseline.

Run:  modal run st_baseline.py
"""
import modal

app = modal.App("supertonic-ar-baseline")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "numpy<2.3", "onnxruntime==1.20.1", "soundfile", "librosa",
        "torch==2.5.1", "transformers==4.46.3", "accelerate", "jiwer",
    )
)

MSA = [
    ("ذهب الطالب إلى المكتبة ليقرأ كتابًا جديدًا عن تاريخ العلوم.",
     "ذَهَبَ الطَّالِبُ إِلَى المَكْتَبَةِ لِيَقْرَأَ كِتَابًا جَدِيدًا عَنْ تَارِيخِ العُلُومِ."),
    ("تشهد المنطقة تطورًا ملحوظًا في مجال الذكاء الاصطناعي.",
     "تَشْهَدُ المِنْطَقَةُ تَطَوُّرًا مَلْحُوظًا فِي مَجَالِ الذَّكَاءِ الاصْطِنَاعِيِّ."),
    ("أعلنت وزارة الصحة عن إطلاق حملة توعية جديدة للحد من انتشار الأمراض المزمنة.",
     "أَعْلَنَتْ وِزَارَةُ الصِّحَّةِ عَنْ إِطْلَاقِ حَمْلَةِ تَوْعِيَةٍ جَدِيدَةٍ لِلْحَدِّ مِنِ انْتِشَارِ الأَمْرَاضِ المُزْمِنَةِ."),
    ("إن العلم نور يضيء طريق الأمم نحو التقدم والازدهار.",
     "إِنَّ العِلْمَ نُورٌ يُضِيءُ طَرِيقَ الأُمَمِ نَحْوَ التَّقَدُّمِ وَالازْدِهَارِ."),
    ("هل يمكنك أن تخبرني عن موعد انطلاق الرحلة القادمة إلى الدوحة؟",
     "هَلْ يُمْكِنُكَ أَنْ تُخْبِرَنِي عَنْ مَوْعِدِ انْطِلَاقِ الرِّحْلَةِ القَادِمَةِ إِلَى الدَّوْحَةِ؟"),
    ("يبلغ عدد سكان المدينة نحو مليوني نسمة، ويعمل معظمهم في قطاع الخدمات.",
     "يَبْلُغُ عَدَدُ سُكَّانِ المَدِينَةِ نَحْوَ مِلْيُونَيْ نَسَمَةٍ، وَيَعْمَلُ مُعْظَمُهُمْ فِي قِطَاعِ الخِدْمَاتِ."),
    ("سأل المعلم تلاميذه عن رأيهم في القصة، فأجابوا بأنها مؤثرة وممتعة.",
     "سَأَلَ المُعَلِّمُ تَلَامِيذَهُ عَنْ رَأْيِهِمْ فِي القِصَّةِ، فَأَجَابُوا بِأَنَّهَا مُؤَثِّرَةٌ وَمُمْتِعَةٌ."),
]
NUMBERS = ["انعقد المؤتمر في عام 2024 بحضور 350 مشاركًا."]
QATARI = [
    "شلونك؟ عساك طيب، وش مسوي اليوم؟",
    "ترى الدوام باجر يبدأ الساعة سبع الصبح، لا تتأخر.",
    "والله الجو اليوم حر وايد، خلنا نقعد في البيت.",
]
VOICES = ["M1", "F1"]


def norm_ar(s: str) -> str:
    import re
    s = re.sub(r"[ً-ْٰـ]", "", s)          # harakat, dagger alef, tatweel
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=3600)
def run():
    import json
    import os
    import sys
    import time
    from unicodedata import normalize

    import numpy as np
    import soundfile as sf
    import torch
    import jiwer

    sys.path.insert(0, f"{V}/repos/supertonic/py")
    from helper import load_text_to_speech, load_voice_style  # official code

    onnx_dir = f"{V}/hf/supertonic-3/onnx"
    out = f"{V}/out/baseline"
    os.makedirs(out, exist_ok=True)

    # --- indexer coverage after the official NFKD preprocessing ---
    idx = json.load(open(f"{onnx_dir}/unicode_indexer.json"))
    all_text = " ".join([a for p in MSA for a in p] + NUMBERS + QATARI)
    nfkd = normalize("NFKD", all_text)
    missing = sorted({c for c in nfkd if idx[ord(c)] in (-1, None)})
    print("chars missing after NFKD:", [f"U+{ord(c):04X}" for c in missing])
    print("hamza/madda combining marks ids:", {f"U+{c:04X}": idx[c] for c in (0x0653, 0x0654, 0x0655)})

    tts = load_text_to_speech(onnx_dir, use_gpu=False)
    sr = tts.sample_rate

    items = []
    for i, (plain, diac) in enumerate(MSA):
        items.append((f"msa{i}_plain", plain, plain))
        items.append((f"msa{i}_diac", diac, plain))
    for i, t in enumerate(NUMBERS):
        items.append((f"num{i}", t, t))
    for i, t in enumerate(QATARI):
        items.append((f"qa{i}", t, t))

    rows = []
    for v in VOICES:
        style = load_voice_style([f"{V}/hf/supertonic-3/voice_styles/{v}.json"])
        for name, text, ref in items:
            np.random.seed(1234)
            t0 = time.time()
            try:
                wav, dur = tts(text, "ar", style, total_step=8, speed=1.05)
            except Exception as e:  # noqa: BLE001
                print(f"[{v}/{name}] FAILED: {e!r}")
                rows.append({"voice": v, "id": name, "error": repr(e)})
                continue
            wav = wav[0, : int(sr * float(dur[0]))]
            path = f"{out}/{v}_{name}.wav"
            sf.write(path, wav, sr)
            rows.append({"voice": v, "id": name, "text": text, "ref": ref,
                         "dur_s": round(float(dur[0]), 2), "synth_s": round(time.time() - t0, 2), "wav": path})

    # --- ASR ---
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3",
                   torch_dtype=torch.float16, device="cuda:0")
    import librosa
    for r in rows:
        if "wav" not in r:
            continue
        y, _ = librosa.load(r["wav"], sr=16000)
        hyp = asr(y, generate_kwargs={"language": "arabic", "task": "transcribe"})["text"]
        r["hyp"] = hyp
        r["cer"] = round(jiwer.cer(norm_ar(r["ref"]), norm_ar(hyp)), 4)
        r["wer"] = round(jiwer.wer(norm_ar(r["ref"]), norm_ar(hyp)), 4)

    json.dump(rows, open(f"{out}/results.json", "w"), ensure_ascii=False, indent=1)
    vol.commit()

    def mean(key, pred):
        xs = [r[key] for r in rows if "cer" in r and pred(r)]
        return round(sum(xs) / len(xs), 4) if xs else None

    print("\n=== per-utterance")
    for r in rows:
        if "cer" in r:
            print(f"{r['voice']} {r['id']:12s} dur={r['dur_s']:5.2f}s CER={r['cer']:.3f} | {r['hyp']}")
    print("\n=== summary (CER / WER)")
    for v in VOICES:
        for grp, pred in [("msa_plain", lambda r: r["id"].endswith("_plain")),
                          ("msa_diac", lambda r: r["id"].endswith("_diac")),
                          ("numbers", lambda r: r["id"].startswith("num")),
                          ("qatari", lambda r: r["id"].startswith("qa"))]:
            p = lambda r, v=v, pred=pred: r["voice"] == v and pred(r)  # noqa: E731
            print(f"{v} {grp:10s} CER={mean('cer', p)} WER={mean('wer', p)}")
