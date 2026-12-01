"""Step 5a: generate (audio, true latent) pairs with the exact PyTorch Supertonic 3.

Texts: Wikipedia sentences in the 31 supported languages (Arabic-heavy).
Each utterance gets a random convex mix of two preset voices, random speed/steps/CFG,
so the distilled encoder sees many timbres. Output: /vol/pairs/shard_XXX.pt

Run:  modal run st_gen.py                 (full)
      modal run st_gen.py --n-ar 40 --n-other 2 --shard-size 40   (smoke)
"""
import modal

app = modal.App("supertonic-ar-gen")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa", "datasets==3.1.0")
    .add_local_python_source("st_common")
)


@app.function(image=image, volumes={V: vol}, timeout=3600, cpu=2, memory=4096)
def wiki_sentences(lang: str, n: int, seed: int = 0):
    import json
    import os
    import random
    import re
    from datasets import load_dataset

    cache = f"{V}/texts/{lang}_{n}_{seed}.json"
    if os.path.exists(cache):
        return [tuple(x) for x in json.load(open(cache))]

    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    cjk = lang in ("ja", "ko")
    lo, hi = (8, 90) if cjk else (25, 200)
    split_re = re.compile(r"(?<=[.!?؟。！？])\s*")
    bad = re.compile(r"[0-9٠-٩\(\)\[\]{}=<>/\\|_*#@&%$^~]")
    latin = re.compile(r"[A-Za-z]")
    out, seen = [], set()
    for art in ds:
        for para in art["text"].split("\n"):
            para = para.strip()
            if len(para) < lo:
                continue
            for s in split_re.split(para):
                s = s.strip()
                if not (lo <= len(s) <= hi) or bad.search(s) or s in seen:
                    continue
                if lang in ("ar", "ru", "uk", "bg", "el", "hi", "ja", "ko") and latin.search(s):
                    continue
                seen.add(s)
                out.append(s)
            if len(out) >= n * 3:
                break
        if len(out) >= n * 3:
            break
    random.Random(seed).shuffle(out)
    print(f"[{lang}] collected {len(out)} candidates")
    res = [(lang, s) for s in out[: n * 2]]   # 2x headroom for the indexer/duration filters
    os.makedirs(f"{V}/texts", exist_ok=True)
    json.dump(res, open(cache, "w"), ensure_ascii=False)
    vol.commit()
    return res


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=7200, memory=16384)
def gen_shard(shard_id: int, items: list, per_shard: int):
    import os
    import random
    import time

    import numpy as np
    import torch
    from st_common import ST3, VOICES

    torch.set_grad_enabled(False)
    st = ST3("cuda")
    rng = random.Random(1000 + shard_id)
    recs, t0, skipped = [], time.time(), 0
    for lang, text in items:
        if len(recs) >= per_shard:
            break
        if not st.text_ok(text, lang):
            skipped += 1
            continue
        a, b = rng.sample(VOICES, 2)
        w = 0.0 if rng.random() < 0.3 else rng.random()
        mix = (a, b, round(w, 3))
        speed = round(rng.uniform(0.9, 1.2), 3)
        steps = rng.choice([6, 8, 8, 12, 16])
        cfg = round(rng.uniform(2.0, 4.0), 2)
        seed = rng.randrange(1 << 30)
        x1, wav, ctx = st.synth(text, lang, mix, speed=speed, steps=steps, cfg_rate=cfg, seed=seed)
        dur = wav.shape[-1] / st.SR
        if dur > 14.0 or dur < 0.8 or not torch.isfinite(wav).all():
            skipped += 1
            continue
        wav = wav.float().cpu().numpy()
        peak = float(np.abs(wav).max())
        recs.append(dict(
            wav=(np.clip(wav, -1, 1) * 32767).astype(np.int16),
            x1=x1.half().cpu().numpy(),
            text=text, lang=lang, mix=mix, speed=speed, steps=steps, cfg=cfg, seed=seed, peak=peak,
        ))
    os.makedirs(f"{V}/pairs", exist_ok=True)
    torch.save(recs, f"{V}/pairs/shard_{shard_id:03d}.pt")
    vol.commit()
    hours = sum(len(r["wav"]) for r in recs) / st.SR / 3600
    print(f"shard {shard_id}: {len(recs)} utts, {hours:.2f} h, skipped {skipped}, {time.time()-t0:.0f}s")
    return len(recs), hours


@app.local_entrypoint()
def main(n_ar: int = 8000, n_other: int = 500, shard_size: int = 500):
    import random
    LANGS = ["ar", "en", "ko", "ja", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
             "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi"]

    jobs = [(l, n_ar if l == "ar" else n_other) for l in LANGS]
    pool = []
    for res in wiki_sentences.starmap(jobs, return_exceptions=True):
        if isinstance(res, Exception):
            print("text job failed:", repr(res)[:300])
            continue
        pool.append(res)
    # keep 2x candidates per language but schedule only the target count, interleaved
    by_lang = {lst[0][0]: lst for lst in pool if lst}
    target = dict(jobs)
    rng = random.Random(0)
    items = []
    for l, lst in by_lang.items():
        items += lst  # headroom kept; shards stop at per_shard
    rng.shuffle(items)
    total = sum(target[l] for l in by_lang)
    n_shards = max(1, total // shard_size)
    chunk = len(items) // n_shards
    args = [(i, items[i * chunk:(i + 1) * chunk], shard_size) for i in range(n_shards)]
    print(f"languages={len(by_lang)} candidates={len(items)} shards={n_shards} x {shard_size}")
    n_utt, n_h = 0, 0.0
    for r in gen_shard.starmap(args, return_exceptions=True):
        if isinstance(r, Exception):
            print("shard failed:", repr(r)[:500])
            continue
        n_utt += r[0]
        n_h += r[1]
    print(f"TOTAL {n_utt} utterances, {n_h:.1f} hours")
