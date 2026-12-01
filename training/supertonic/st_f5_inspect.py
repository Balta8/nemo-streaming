"""Inspect F5-TTS internals needed for the bot fine-tune (vocab extension for tags, CLI args, data prep)."""
import modal

app = modal.App("f5-inspect")
hab = modal.Volume.from_name("habibi-weights")
image = modal.Image.debian_slim(python_version="3.11").apt_install("git", "ffmpeg").pip_install("f5-tts", "safetensors", "torch")


@app.function(image=image, volumes={"/hab": hab}, timeout=900)
def inspect():
    import glob
    import os
    import subprocess

    import f5_tts
    import torch
    from safetensors.torch import load_file

    root = list(f5_tts.__path__)[0]
    print("f5 root", root)
    for name in ("finetune_cli.py", "prepare_csv_wavs.py"):
        p = glob.glob(f"{root}/**/{name}", recursive=True)
        print(name, p)
        if p:
            src = open(p[0]).read()
            for line in src.splitlines():
                if "add_argument" in line or "def " in line[:8] or "tokenizer" in line and "path" in line:
                    print("   ", line.strip()[:150])
    sd = load_file("/hab/MSA/model_200000.safetensors")
    ks = [k for k in sd if "text_embed" in k and k.endswith("weight") and sd[k].dim() == 2]
    print("MSA embed keys:", [(k, tuple(sd[k].shape)) for k in ks], "n keys", len(sd), "first", list(sd)[:3])
    q = torch.load("/hab/QTR/model_last.pt", map_location="cpu", weights_only=False)
    print("QTR top keys", list(q)[:6])
    for vocab in ("/hab/MSA/vocab.txt", "/hab/QTR/vocab.txt"):
        v = open(vocab, encoding="utf-8").read().split("\n")
        print(vocab, "size", len(v), "has < >", "<" in v, ">" in v, "has a-z", sum(1 for c in "abcdefghijklmnopqrstuvwxyz" if c in v),
              "sample", v[:40])
    ds = glob.glob(f"{root}/**/dataset.py", recursive=True)
    for p in ds:
        for line in open(p).read().splitlines():
            if "_char" in line or "_custom" in line or "tokenizer" in line:
                print("dataset.py:", line.strip()[:150])
    ut = glob.glob(f"{root}/model/utils.py")
    for p in ut:
        for line in open(p).read().splitlines():
            if "def get_tokenizer" in line or "vocab" in line[:80] and "open" in line or "_char" in line or "_custom" in line:
                print("utils.py:", line.strip()[:150])
