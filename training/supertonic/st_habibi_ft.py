"""Fine-tune Habibi-TTS MSA (F5-TTS, Apache 2.0) on the bot data, with emotion + event tags.

Goal: Supertonic's quality and calm pacing (it learned them from this same data) + Habibi's voice cloning.

prep  : bot clips (/vol/real/bot_raw, 48 kHz) + train_text (/vol/real/batch-10h.jsonl)
        -> 24 kHz wavs + metadata.csv -> F5 prepare_csv_wavs -> raw.arrow / duration.json
        Tags become NEW single characters (Unicode private use, U+E000...), appended to the MSA vocab; the
        checkpoint's text embedding gets one new row per tag (initialised at the mean row), so the model can learn
        them instead of reading '<' as an unknown (= space). The 64 held-out ids of bot_v2.pt are left out.
train : accelerate + f5_tts finetune_cli from the extended MSA checkpoint; checkpoints land on the volume.

Run:  modal run st_habibi_ft.py::prep
      modal run --detach st_habibi_ft.py::train --updates 10000
Volume: habibi-bot-ft (created on first use)  ->  /out/data/bot_custom, /out/ckpts/bot, /out/pretrained_ext.safetensors
"""
import modal

app = modal.App("habibi-bot-ft")
hab = modal.Volume.from_name("habibi-weights")
vol = modal.Volume.from_name("supertonic-ar")
out = modal.Volume.from_name("habibi-bot-ft", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git", "ffmpeg")
         .pip_install("f5-tts", "soundfile", "soxr", "safetensors", "torch", "torchaudio", "tensorboard"))
VOLS = {"/hab": hab, "/vol": vol, "/out": out}
TAGS = ["happy", "sad", "calm", "angry", "laugh", "sigh", "breath", "gasp", "crying", "cough", "whispering",
        "short-pause", "long-pause"]
TAG_CHAR = {t: chr(0xE000 + i) for i, t in enumerate(TAGS)}      # stable mapping, also used at inference
HARAKAT = "ًٌٍَُِّْٰٕٓٔـ"


def encode_tags(text: str) -> str:
    """'<happy> أهلا <laugh> وسهلا' -> ' أهلا  وسهلا' (one char per tag)."""
    import re
    t = "".join(c for c in text if c not in HARAKAT)
    # Habibi's MSA vocab has no Arabic punctuation: '،' '؛' '؟' were read as spaces (no pauses). Use the Latin ones.
    t = t.replace("،", ",").replace("؛", ",").replace("؟", "?")
    t = re.sub(r"<\s*([a-z][a-z -]*?)\s*>", lambda m: TAG_CHAR.get(m[1].replace(" ", "-"), " "), t)
    return re.sub(r"\s+", " ", t).strip()


def f5_pkg():
    import f5_tts
    return list(f5_tts.__path__)[0]                                                 # .../site-packages/f5_tts


def f5_site():
    import os
    return os.path.abspath(os.path.join(f5_pkg(), "..", ".."))                      # where data/ and ckpts/ resolve


@app.function(image=image, volumes=VOLS, cpu=8, memory=32768, timeout=3 * 3600)
def prep():
    import glob
    import json
    import os
    import subprocess

    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from safetensors.torch import load_file, save_file

    rows = {}
    for line in open("/vol/real/batch-10h.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r["train_text"]
    held = {r["id"] for r in torch.load("/vol/ft/bot_v2.pt", weights_only=False)[-64:]}
    os.makedirs("/out/wavs", exist_ok=True)
    meta, secs, skipped = [], 0.0, 0
    for p in sorted(glob.glob("/vol/real/bot_raw/*.wav")):
        cid = os.path.basename(p)[:-4]
        if cid in held or cid not in rows or "partial" in cid:
            skipped += 1
            continue
        dst = f"/out/wavs/{cid}.wav"
        if not os.path.exists(dst):
            y, sr = sf.read(p, dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            y = soxr.resample(y, sr, 24000)
            sf.write(dst, y, 24000, subtype="PCM_16")
        n = sf.info(dst).duration
        if not 1.0 <= n <= 30.0:
            skipped += 1
            continue
        meta.append((dst, encode_tags(rows[cid])))
        secs += n
    os.makedirs("/out/input", exist_ok=True)
    with open("/out/input/metadata.csv", "w", encoding="utf-8") as f:
        f.write("audio_file|text\n")
        for a, t in meta:
            f.write(f"{a}|{t}\n")
    print(f"{len(meta)} clips, {secs / 3600:.2f} h (skipped {skipped}, held out {len(held)})", flush=True)

    data_dir = "/out/data/bot_custom"
    emilia = f"{f5_site()}/data/Emilia_ZH_EN_pinyin"          # F5's fine-tune prep insists on this vocab path;
    os.makedirs(emilia, exist_ok=True)                          # give it the MSA vocab (replaced right after)
    import shutil
    shutil.copy("/hab/MSA/vocab.txt", f"{emilia}/vocab.txt")
    prep_script = f"{f5_pkg()}/train/datasets/prepare_csv_wavs.py"
    subprocess.run(["python", prep_script, "/out/input/metadata.csv", data_dir], check=True)
    vocab = open("/hab/MSA/vocab.txt", encoding="utf-8").read().split("\n")
    if vocab and vocab[-1] == "":
        vocab = vocab[:-1]
    base_n = len(vocab)
    vocab += [TAG_CHAR[t] for t in TAGS]
    with open(f"{data_dir}/vocab.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(vocab) + "\n")
    used = set("".join(t for _, t in meta))
    unknown = sorted(c for c in used if c not in set(vocab))
    print(f"vocab {base_n} -> {len(vocab)}; chars in data not in vocab (read as space): {unknown[:40]}", flush=True)

    sd = load_file("/hab/MSA/model_200000.safetensors")
    for k in [k for k in sd if k.endswith("text_embed.text_embed.weight")]:
        w = sd[k]
        add = len(vocab) + 1 - w.shape[0]          # F5 keeps one extra row (index 0 filler) beyond the vocab size
        if add > 0:
            new = w.mean(0, keepdim=True).repeat(add, 1) + 0.01 * torch.randn(add, w.shape[1])
            sd[k] = torch.cat([w, new.to(w.dtype)], 0)
        print(k, tuple(w.shape), "->", tuple(sd[k].shape), flush=True)
    save_file(sd, "/out/pretrained_ext.safetensors")
    json.dump({"tags": TAG_CHAR, "base_vocab": base_n, "clips": len(meta), "hours": secs / 3600},
              open("/out/prep.json", "w"), ensure_ascii=False)
    out.commit()


@app.function(image=image, volumes=VOLS, gpu="A100-80GB", memory=65536, timeout=12 * 3600)
def train(updates: int = 10000, lr: float = 1e-5, batch_frames: int = 38400, save_every: int = 2000):
    import glob
    import json
    import os
    import subprocess
    import threading
    import time

    site = f5_site()
    os.makedirs(f"{site}/data", exist_ok=True)
    os.makedirs("/out/ckpts/bot", exist_ok=True)
    for link, target in ((f"{site}/data/bot_custom", "/out/data/bot_custom"), (f"{site}/ckpts", "/out/ckpts")):
        if not os.path.exists(link):
            os.symlink(target, link)
    info = json.load(open("/out/prep.json"))
    per_epoch = max(1, int(info["hours"] * 3600 * 24000 / 256 / batch_frames))
    epochs = max(1, updates // per_epoch + 1)
    print(f"{info['clips']} clips / {info['hours']:.2f} h, ~{per_epoch} updates/epoch -> {epochs} epochs", flush=True)

    stop = threading.Event()

    def committer():                                    # checkpoints reach the volume while training runs
        while not stop.wait(600):
            try:
                out.commit()
            except Exception as e:
                print("commit failed:", e)
    threading.Thread(target=committer, daemon=True).start()
    cli = f"{f5_pkg()}/train/finetune_cli.py"
    cmd = ["accelerate", "launch", "--mixed_precision", "bf16", cli,
           "--exp_name", "F5TTS_v1_Base", "--dataset_name", "bot", "--finetune",
           "--pretrain", "/out/pretrained_ext.safetensors", "--tokenizer", "custom",
           "--tokenizer_path", "/out/data/bot_custom/vocab.txt", "--learning_rate", str(lr),
           "--batch_size_per_gpu", str(batch_frames), "--batch_size_type", "frame", "--max_samples", "64",
           "--grad_accumulation_steps", "1", "--max_grad_norm", "1.0", "--epochs", str(epochs),
           "--num_warmup_updates", "500", "--save_per_updates", str(save_every), "--last_per_updates", "500",
           "--logger", "tensorboard"]
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True)
    finally:
        stop.set()
        out.commit()
        print(f"done in {(time.time() - t0) / 3600:.2f} h; ckpts: {sorted(os.listdir('/out/ckpts/bot'))}", flush=True)
