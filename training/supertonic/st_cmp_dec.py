"""Are the official Supertonic 3 vocoder and blue-codec's decoder the same weights, a fine-tune, or unrelated?

Matches tensors by shape in module order and prints relative differences.
Run:  modal run st_cmp_dec.py
"""
import modal

app = modal.App("supertonic-ar-cmp-dec")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "torchaudio==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "librosa")
    .add_local_python_source("st_common")
)


@app.function(image=image, volumes={V: vol}, cpu=4.0, memory=8192, timeout=900)
def cmp():
    import torch

    from st_common import ST3, _paths

    _paths()
    from bluecodec import BlueCodec

    voc = ST3("cpu", voc_only=True).voc
    dec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device="cpu").decoder
    a = [(k, v) for k, v in voc.state_dict().items() if v.dtype.is_floating_point]
    b = [(k, v) for k, v in dec.state_dict().items() if v.dtype.is_floating_point]
    print(f"official tensors {len(a)}, blue tensors {len(b)}")
    print("official-only:", [k for k, v in a][:6], "...")
    bd = dict(b)
    print("blue-only:", [k for k, _ in b if k not in dict(a)][:6])
    rels, same = [], 0
    for k, v in a:
        w = bd.get(k)
        if w is None or w.shape != v.shape:
            continue
        rel = float((v - w).norm() / (w.norm() + 1e-12))
        rels.append((rel, k, k))
        same += rel < 1e-6
    rels.sort()
    print(f"matched {len(rels)} tensors; identical {same}; median rel diff {rels[len(rels) // 2][0]:.4f}; "
          f"max {rels[-1][0]:.4f}")
    for r, k, kb in rels[-5:]:
        print(f"  most different: {k} vs {kb}: {r:.4f}")
    for r, k, kb in rels[:3]:
        print(f"  least different: {k} vs {kb}: {r:.6f}")
