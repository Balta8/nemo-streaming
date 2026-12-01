"""Step 5b: distill the missing Supertonic 3 speech-autoencoder ENCODER.

Supervised on (audio, true latent) pairs the released model generated itself
(st_gen.py), initialised from blue-codec's encoder, with an extra reconstruction
loss through the frozen official vocoder.

Eval (every --eval-every steps, and at step 0 = blue-codec as-is):
  - val latent corr / relative error on full utterances
  - flow-matching loss of the pretrained VE on recovered latents vs the true ones
    (ratio -> 1.0 means the encoder lands in the space the TTL was trained on)
  - real human clips: round trip through the official decoder (mel L1)

v2 (real audio): --real clartts,fleurs,bot adds batches of real Arabic speech (st_real.py) with a
reconstruction-only loss (multi-res log-mel + log-STFT through the frozen vocoder); 16 kHz sources
are compared band-limited. Extra eval on the listening-test clips in /vol/out/roundtrip
(real_clartts / real_fleurs / real_bot mel L1), and with --save-all a checkpoint + wavs per eval.

Run:  modal run st_train_enc.py --steps 200 --eval-every 100 --max-shards 2 --run smoke
      modal run --detach st_train_enc.py                                       # v1
      modal run --detach st_train_enc.py --run enc_distill_v2 --real clartts,fleurs,bot --real-batch 16 \
          --batch 16 --lr 1e-4 --rec-w 1.0 --real-w 1.0 --stft-w 0.5 --save-all   # v2
"""
import modal

app = modal.App("supertonic-ar-enc")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub",
                 "tqdm", "torch==2.5.1", "torchaudio==2.5.1", "librosa")
    .add_local_python_source("st_common")
)


@app.function(image=image, volumes={V: vol}, gpu="A100", timeout=6 * 3600, memory=65536, cpu=8)
def train(steps: int = 30000, batch: int = 32, crop: int = 40, lr: float = 2e-4, rec_w: float = 0.1,
          eval_every: int = 2500, max_shards: int = 0, run: str = "enc_distill_v1",
          real: str = "", real_batch: int = 0, lat_w: float = 1.0, real_w: float = 1.0, stft_w: float = 0.0,
          save_all: bool = False):
    import glob
    import json
    import math
    import os
    import random
    import sys
    import time

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from st_common import ST3, MultiResMel, mel_l1_np, _paths

    _paths()
    from bluecodec import BlueCodec

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = f"{V}/runs/{run}"
    os.makedirs(out, exist_ok=True)
    log = open(f"{out}/log.txt", "a")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    # ---------------- data ----------------
    shards = sorted(glob.glob(f"{V}/pairs/shard_*.pt"))
    if max_shards:
        shards = shards[:max_shards]
    val_recs = torch.load(shards[0], weights_only=False)[:64]
    train_recs = []
    t0 = time.time()
    for p in shards[1:] if len(shards) > 1 else shards:
        train_recs += [(r["wav"], r["x1"]) for r in torch.load(p, weights_only=False)]
    hours = sum(len(w) for w, _ in train_recs) / 44100 / 3600
    P(f"train utts={len(train_recs)} ({hours:.1f} h) val={len(val_recs)} shards={len(shards)} load={time.time()-t0:.0f}s")
    real_sets = {}
    for name in [s for s in real.split(",") if s] if real_batch > 0 else []:
        recs = [(r["wav"], int(r["band"])) for r in torch.load(f"{V}/real/{name}.pt", weights_only=False)]
        real_sets[name] = recs
        P(f"real {name}: {len(recs)} clips ({sum(len(w) for w, _ in recs) / 44100 / 3600:.1f} h)")
    P(f"args: {json.dumps(dict(steps=steps, batch=batch, real_batch=real_batch, lr=lr, lat_w=lat_w, rec_w=rec_w, real_w=real_w, stft_w=stft_w, real=real))}")

    # ---------------- models ----------------
    st = ST3(dev)                                   # frozen exact Supertonic 3 (vocoder + TTL for eval)
    codec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device=dev)
    enc, melx = codec.encoder, codec.mel_transform.to(dev)
    del codec.decoder
    enc.train()
    mrm = MultiResMel().to(dev)
    import torchaudio.functional as AF

    def stft_loss(y_hat, y):  # multi-res log-magnitude STFT L1 (linear freq: catches buzz / harshness)
        tot = 0.0
        for n in (256, 1024, 4096):
            win = torch.hann_window(n, device=y.device)
            S = lambda s: torch.stft(s, n, n // 4, window=win, return_complex=True).abs().clamp(min=1e-5).log()  # noqa: E731
            tot = tot + F.l1_loss(S(y_hat), S(y))
        return tot / 3

    def bandlimit(y, band):  # match a 16 kHz source: drop what it never had
        return AF.resample(AF.resample(y, 44100, band), band, 44100)[..., : y.shape[-1]] if band < 40000 else y
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, betas=(0.8, 0.99), weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    HOPC = 512 * 6  # samples per compressed latent frame

    def encode_full(wav):  # wav [B, N] with N multiple of 3072 -> x144 [B,144,N/3072]
        z = enc(melx(wav))[..., : wav.shape[-1] // 512]
        return st.to_x144(z)

    # ---------------- eval ----------------
    humans = []
    for p in sorted(glob.glob(f"{V}/hf/supertonic-3/audio_samples/*_reference.wav")):
        y, sr0 = sf.read(p, dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        if sr0 != 44100:
            y = librosa.resample(y, orig_sr=sr0, target_sr=44100)
        y = y[: len(y) // HOPC * HOPC]
        humans.append((os.path.basename(p).split("_")[0], y))
    real_eval = []  # the listening-test clips (ClArTTS test, FLEURS validation, held-out bot clips)
    for p in sorted(glob.glob(f"{V}/out/roundtrip/*_orig.wav")):
        y, _ = sf.read(p, dtype="float32")
        name = os.path.basename(p)[: -len("_orig.wav")]
        real_eval.append((name, name.split("_")[0], y[: len(y) // HOPC * HOPC]))

    @torch.no_grad()
    def evaluate(step):
        enc.eval()
        corrs, rels = [], []
        for r in val_recs:
            w = torch.from_numpy(r["wav"].astype(np.float32) / 32767).to(dev)[None]
            x1 = torch.from_numpy(r["x1"].astype(np.float32)).to(dev)[None]
            xh = encode_full(w)[..., : x1.shape[-1]]
            corrs.append(float(torch.corrcoef(torch.stack([xh.flatten(), x1.flatten()]))[0, 1]))
            rels.append(float((xh - x1).norm() / x1.norm()))
        own, rec = [], []
        for r in val_recs[:8]:
            ctx = st.context(r["text"], r["lang"], tuple(r["mix"]), r["speed"])
            w = torch.from_numpy(r["wav"].astype(np.float32) / 32767).to(dev)[None]
            x1 = torch.from_numpy(r["x1"].astype(np.float32)).to(dev)
            xh = encode_full(w)[0, :, : x1.shape[-1]]
            own.append(st.fm_loss(x1, ctx))
            rec.append(st.fm_loss(xh, ctx))
        hum = []
        for name, y in humans:
            w = torch.from_numpy(y).to(dev)[None]
            wr = st.voc(encode_full(w)).reshape(-1).float().cpu().numpy()
            hum.append(mel_l1_np(y, wr))
            if step % (eval_every * 4) == 0 or step == steps:
                sf.write(f"{out}/human_{name}_step{step}.wav", wr, 44100)
        res = dict(step=step, corr=float(np.mean(corrs)), rel=float(np.mean(rels)),
                   fm_own=float(np.mean(own)), fm_rec=float(np.mean(rec)),
                   fm_ratio=float(np.mean(rec) / np.mean(own)), human_melL1=float(np.mean(hum)))
        groups = {}
        for name, g, y in real_eval:
            w = torch.from_numpy(y).to(dev)[None]
            wr = st.voc(encode_full(w)).reshape(1, -1)[..., : w.shape[-1]]
            if g == "fleurs":
                wr = bandlimit(wr, 16000)
            wr = wr.reshape(-1).float().cpu().numpy()
            groups.setdefault(g, []).append(mel_l1_np(y, wr))
            if save_all:
                os.makedirs(f"{out}/eval_wavs", exist_ok=True)
                sf.write(f"{out}/eval_wavs/{name}_step{step}.wav", wr, 44100)
        for g, v in groups.items():
            res[f"real_{g}"] = float(np.mean(v))
        if groups:
            res["real_mean"] = float(np.mean([x for v in groups.values() for x in v]))
        P("EVAL", json.dumps(res))
        enc.train()
        return res

    best = evaluate(0)
    best_ratio = best["fm_ratio"]

    # ---------------- train ----------------
    rng = random.Random(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        recs = [train_recs[rng.randrange(len(train_recs))] for _ in range(batch)]
        C = min(crop, min(x.shape[-1] for _, x in recs))
        wavs, tgts = [], []
        for w, x in recs:
            k = rng.randrange(0, x.shape[-1] - C + 1)
            wavs.append(torch.from_numpy(w[k * HOPC:(k + C) * HOPC].astype(np.float32) / 32767))
            tgts.append(torch.from_numpy(x[:, k:k + C].astype(np.float32)))
        wav = torch.stack(wavs).to(dev, non_blocking=True)
        x1 = torch.stack(tgts).to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = enc(melx(wav))[..., : C * 6]
        xh = st.to_x144(z.float())
        inner = slice(1, C - 1) if C > 2 else slice(0, C)
        l1 = F.l1_loss(xh[..., inner], x1[..., inner])
        l2 = F.mse_loss(xh[..., inner], x1[..., inner])
        loss = lat_w * (l1 + 4.0 * l2)
        lrec = torch.zeros((), device=dev)
        if rec_w > 0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                wr = st.voc(xh).reshape(wav.shape[0], -1)
            lrec = mrm(wr.float()[:, HOPC:], wav[:, HOPC:])
            if stft_w > 0:
                lrec = lrec + stft_w * stft_loss(wr.float()[:, HOPC:], wav[:, HOPC:])
            loss = loss + rec_w * lrec
        lreal = torch.zeros((), device=dev)
        if real_sets:
            names = list(real_sets)
            picks = [real_sets[names[rng.randrange(len(names))]] for _ in range(real_batch)]
            picks = [s[rng.randrange(len(s))] for s in picks]
            Cr = min(crop, min(len(w) // HOPC for w, _ in picks))
            rw, bands = [], []
            for w, band in picks:
                k = rng.randrange(0, len(w) // HOPC - Cr + 1)
                rw.append(torch.from_numpy(w[k * HOPC:(k + Cr) * HOPC].astype(np.float32) / 32767))
                bands.append(band)
            rw = torch.stack(rw).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zr = enc(melx(rw))[..., : Cr * 6]
                yr = st.voc(st.to_x144(zr.float())).reshape(rw.shape[0], -1)
            yr = yr.float()[:, : rw.shape[-1]]
            lim = torch.tensor([b < 40000 for b in bands], device=dev)
            if lim.any():
                yr = torch.where(lim[:, None], bandlimit(yr, 16000), yr)
            lreal = mrm(yr[:, HOPC:], rw[:, HOPC:])
            if stft_w > 0:
                lreal = lreal + stft_w * stft_loss(yr[:, HOPC:], rw[:, HOPC:])
            loss = loss + real_w * lreal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            P(f"step {step} loss={loss.item():.4f} l1={l1.item():.4f} l2={l2.item():.5f} rec={lrec.item():.3f} "
              f"real={lreal.item():.3f} "
              f"gn={float(gn):.2f} lr={sched.get_last_lr()[0]:.2e} {(time.time()-t0)/step:.3f}s/it")
        if step % eval_every == 0 or step == steps:
            res = evaluate(step)
            sd = {k: v.detach().float().cpu().contiguous() for k, v in enc.state_dict().items()}
            save_file(sd, f"{out}/encoder_last.safetensors")
            if save_all:
                save_file(sd, f"{out}/encoder_step{step}.safetensors")
            if res["fm_ratio"] < best_ratio:
                best_ratio = res["fm_ratio"]
                save_file(sd, f"{out}/encoder_best.safetensors")
                P(f"  new best fm_ratio={best_ratio:.3f}")
            vol.commit()
    P("done; best fm_ratio", best_ratio)
    vol.commit()
