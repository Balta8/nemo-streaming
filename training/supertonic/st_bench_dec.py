"""CPU speed: blue-codec's own decoder vs the official Supertonic 3 vocoder (both PyTorch, same latents).

Reports parameter counts, then decode time / RTF for 1 s, 3 s, 10 s of audio at 1/2/4/8 threads,
plus the official ONNX vocoder at the same lengths as the reference for what ships today.
Also decodes a 10 s clip in independent ~2 s chunks (sentence-chunk streaming) and saves the wavs,
to hear whether blue's decoder leaves seams at chunk edges.

Run:  modal run st_bench_dec.py
"""
import modal

app = modal.App("supertonic-ar-bench-dec")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "torchaudio==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "librosa")
    .add_local_python_source("st_common")
)
SR = 44100


@app.function(image=image, volumes={V: vol}, cpu=8.0, memory=16384, timeout=3600)
def bench():
    import glob
    import json
    import os
    import statistics
    import time

    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch

    from st_common import ST3, _paths

    _paths()
    from bluecodec import BlueCodec

    torch.set_grad_enabled(False)
    st = ST3("cpu", voc_only=True)
    codec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device="cpu")
    voc, dec = st.voc.eval(), codec.decoder.eval()
    n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
    print(f"params: official vocoder {n(voc):.2f}M | blue decoder {n(dec):.2f}M | blue encoder {n(codec.encoder):.2f}M")
    print("blue decoder top modules:", [f"{k}:{type(m).__name__}" for k, m in dec.named_children()])

    clip = sorted(glob.glob(f"{V}/out/roundtrip/bot_*_orig.wav"))[0]
    y, _ = sf.read(clip, dtype="float32")
    while len(y) < SR * 11:
        y = np.concatenate([y, y])
    w = torch.from_numpy(y[: SR * 11 // 3072 * 3072])[None]
    z24 = codec.encode(w)                                   # [1, 24, T] at ~86 Hz
    x144 = st.to_x144(z24)                                  # what the official vocoder takes
    fps = z24.shape[-1] / (w.shape[-1] / SR)
    print(f"latent frames/s: z24 {fps:.1f}, x144 {x144.shape[-1] / (w.shape[-1] / SR):.1f}")

    o = ort.SessionOptions()
    rows = []
    for threads in (1, 2, 4, 8):
        torch.set_num_threads(threads)
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        onnx_voc = ort.InferenceSession(f"{V}/hf/supertonic-3/onnx/vocoder.onnx", sess_options=o,
                                        providers=["CPUExecutionProvider"])
        for sec in (1, 3, 10):
            Tz = int(round(sec * fps / 6)) * 6
            zz, xx = z24[..., :Tz], x144[..., : Tz // 6]
            runs = {
                "official_torch": lambda: voc(xx),
                "official_onnx": lambda: onnx_voc.run(None, {onnx_voc.get_inputs()[0].name: xx.numpy()}),
                "blue_torch": lambda: dec(zz) if not hasattr(codec, "decode") else codec.decode(zz),
            }
            for name, fn in runs.items():
                fn()  # warmup
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    fn()
                    ts.append(time.perf_counter() - t0)
                med = statistics.median(ts)
                r = dict(threads=threads, audio_s=sec, model=name, decode_s=round(med, 4), rtf=round(med / sec, 4))
                rows.append(r)
                print(json.dumps(r), flush=True)

    # chunked (sentence-level streaming) decode with blue: independent ~2 s chunks, concatenated
    torch.set_num_threads(4)
    out = f"{V}/out/bench_dec"
    os.makedirs(out, exist_ok=True)
    T = z24.shape[-1] // 6 * 6
    full = codec.decode(z24[..., :T]).reshape(-1).numpy()
    step = int(round(2 * fps / 6)) * 6
    parts = [codec.decode(z24[..., i:min(i + step, T)]).reshape(-1).numpy() for i in range(0, T, step)]
    chunked = np.concatenate(parts)[: len(full)]
    sf.write(f"{out}/blue_full.wav", full, SR)
    sf.write(f"{out}/blue_chunked_2s.wav", chunked, SR)
    sf.write(f"{out}/official_full.wav", voc(x144[..., : T // 6]).reshape(-1).numpy(), SR)
    diff = float(np.abs(full[: len(chunked)] - chunked).mean() / (np.abs(full).mean() + 1e-9))
    print(f"blue chunked-vs-full relative diff: {diff:.4f}")
    vol.commit()
    json.dump(rows, open(f"{out}/bench_dec.json", "w"), indent=1)

    print("\nthreads audio  official_onnx  official_torch  blue_torch   (decode seconds, RTF in brackets)")
    for threads in (1, 2, 4, 8):
        for sec in (1, 3, 10):
            g = {r["model"]: r for r in rows if r["threads"] == threads and r["audio_s"] == sec}
            print(f"{threads:>7} {sec:>4}s  " + "  ".join(
                f"{g[m]['decode_s']:7.3f} ({g[m]['rtf']:.3f})" for m in ("official_onnx", "official_torch", "blue_torch")))
