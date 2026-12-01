"""CPU streaming benchmark for the official Supertonic 3 ONNX (no GPU needed).

Measures time-to-first-audio (TTFA) and RTF for Arabic paragraphs, comparing
  - first chunk = whole first sentence (official chunking)
  - first chunk = first 3 words (ending with "," so the preprocessor adds no period)
across denoising steps {8, 5, 4} and ONNX thread counts {1, 2, 4, 8}.

Run:  modal run st_bench.py
"""
import modal

app = modal.App("supertonic-ar-bench")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile")

PARAS = [
    "أعلنت وزارة الصحة عن إطلاق حملة توعية جديدة للحد من انتشار الأمراض المزمنة. وتستهدف الحملة طلاب المدارس والجامعات في جميع أنحاء البلاد.",
    "هل يمكنك أن تخبرني عن موعد انطلاق الرحلة القادمة إلى الدوحة؟ أريد أن أحجز مقعدين بجانب النافذة إن أمكن.",
    "تشهد المنطقة تطورًا ملحوظًا في مجال الذكاء الاصطناعي، وتسعى الحكومات إلى تبني هذه التقنيات في التعليم والصحة والخدمات العامة.",
]


def split_stream(text, first_words):
    import sys
    sys.path.insert(0, f"{V}/repos/supertonic/py")
    from helper import chunk_text
    if not first_words:
        return chunk_text(text, 300)
    words = text.split()
    head = " ".join(words[:first_words]).rstrip("،,.؟?!") + "،"
    rest = " ".join(words[first_words:])
    return [head] + (chunk_text(rest, 300) if rest else [])


@app.function(image=image, volumes={V: vol}, cpu=8.0, memory=8192, timeout=3600)
def bench():
    import json
    import os
    import statistics
    import sys
    import time

    import numpy as np
    import onnxruntime as ort
    import soundfile as sf

    sys.path.insert(0, f"{V}/repos/supertonic/py")
    from helper import TextToSpeech, load_cfgs, load_text_processor, load_voice_style

    onnx_dir = f"{V}/hf/supertonic-3/onnx"
    out = f"{V}/out/bench"
    os.makedirs(out, exist_ok=True)
    cfgs = load_cfgs(onnx_dir)
    style = load_voice_style([f"{V}/hf/supertonic-3/voice_styles/M1.json"])
    print("cpu count seen:", os.cpu_count())

    def make(threads):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        t0 = time.time()
        s = [ort.InferenceSession(f"{onnx_dir}/{n}.onnx", sess_options=o, providers=["CPUExecutionProvider"])
             for n in ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]]
        return TextToSpeech(cfgs, load_text_processor(onnx_dir), *s), time.time() - t0

    rows = []
    for threads in [1, 2, 4, 8]:
        tts, load_s = make(threads)
        tts.batch(["تجربة."], ["ar"], style, 4)  # warmup
        for steps in [8, 5, 4]:
            for fw in [0, 3]:
                ttfas, rtfs, first_audio = [], [], []
                for rep in range(3):
                    for pi, para in enumerate(PARAS):
                        chunks = split_stream(para, fw)
                        np.random.seed(rep)
                        t0 = time.perf_counter()
                        wavs, ttfa = [], None
                        for c in chunks:
                            w, d = tts.batch([c], ["ar"], style, steps)
                            w = w[0, : int(tts.sample_rate * float(d[0]))]
                            if ttfa is None:
                                ttfa = time.perf_counter() - t0
                                first_audio.append(len(w) / tts.sample_rate)
                            wavs.append(w)
                        total = time.perf_counter() - t0
                        audio_s = sum(len(w) for w in wavs) / tts.sample_rate
                        ttfas.append(ttfa)
                        rtfs.append(total / audio_s)
                        if rep == 0 and threads == 8:
                            gap = np.zeros(int(0.08 * tts.sample_rate), np.float32)
                            cat = np.concatenate([x for w in wavs for x in (w, gap)])
                            sf.write(f"{out}/p{pi}_steps{steps}_first{fw or 'sent'}.wav", cat, tts.sample_rate)
                r = dict(threads=threads, steps=steps, first=("3 words" if fw else "sentence"),
                         ttfa_med=round(statistics.median(ttfas), 3), ttfa_max=round(max(ttfas), 3),
                         rtf=round(statistics.median(rtfs), 3), first_chunk_audio_s=round(statistics.median(first_audio), 2),
                         load_s=round(load_s, 2))
                rows.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(rows, open(f"{out}/bench_cpu.json", "w"), indent=1)
    vol.commit()
    print("\nthreads steps first      TTFA(med/max)   RTF    xRT  first-chunk-audio")
    for r in rows:
        print(f"{r['threads']:>7} {r['steps']:>5} {r['first']:9s} {r['ttfa_med']:6.3f}/{r['ttfa_max']:6.3f}s "
              f"{r['rtf']:6.3f} {1/r['rtf']:5.1f}x  {r['first_chunk_audio_s']:.2f}s")
