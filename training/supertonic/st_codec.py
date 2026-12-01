"""Step 4: is blue-codec's encoder compatible with Supertonic 3's latent space?

For Arabic sentences we synthesize with the exact PyTorch port and keep the latent x1
the model produced. Then:
  wav --blue encoder--> z24 --official stats--> x1_hat (144-ch normalized, compressed)
and check
  1. corr(x1_hat, x1)                       (same latent space?)
  2. official vocoder(x1_hat) vs wav         (round trip through the *official* decoder)
  3. flow-matching loss of the pretrained VE on x1_hat vs x1 vs a mismatched latent
Also round-trips the real human reference clips shipped with supertonic-3.

Run:  modal run st_codec.py
"""
import modal

app = modal.App("supertonic-ar-codec")
vol = modal.Volume.from_name("supertonic-ar")
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.3", "onnxruntime==1.20.1", "soundfile", "scipy", "safetensors", "huggingface_hub", "tqdm",
                 "torch==2.5.1", "torchaudio==2.5.1", "librosa")
)

SENTS = [
    "أعلنت وزارة الصحة عن إطلاق حملة توعية جديدة للحد من انتشار الأمراض المزمنة.",
    "هل يمكنك أن تخبرني عن موعد انطلاق الرحلة القادمة إلى الدوحة؟",
    "سأل المعلم تلاميذه عن رأيهم في القصة، فأجابوا بأنها مؤثرة وممتعة.",
]


@app.function(image=image, volumes={V: vol}, gpu="A10G", timeout=3600)
def run():
    import glob
    import json
    import os
    import sys

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    torch.set_grad_enabled(False)
    dev = "cuda"
    sys.path.insert(0, f"{V}/repos/yentur-v3-pytorch")
    sys.path.insert(0, f"{V}/repos/supertonic/py")
    sys.path.insert(0, f"{V}/repos/blue-codec/src")
    from helper import load_voice_style, UnicodeProcessor, get_latent_mask
    import supertonic_v3 as s3
    from bluecodec import BlueCodec
    from bluecodec.utils import compress_latents

    W = f"{V}/hf/omeryentur-v3-pt"
    onnx_dir = f"{V}/hf/supertonic-3/onnx"
    cfg = json.load(open(f"{onnx_dir}/tts.json"))
    SR, BC, CCF = cfg["ae"]["sample_rate"], cfg["ae"]["base_chunk_size"], cfg["ttl"]["chunk_compress_factor"]
    out = f"{V}/out/codec"
    os.makedirs(out, exist_ok=True)

    voc = s3.Vocoder().eval(); voc.load_state_dict(load_file(f"{W}/vocoder.safetensors"))
    dp = s3.DurationPredictor(vocab_size=8322).eval(); dp.load_state_dict(load_file(f"{W}/duration_predictor.safetensors"))
    te = s3.build_text_encoder(); te.load_state_dict(load_file(f"{W}/text_encoder.safetensors"))
    ve = s3.build_vector_estimator(); ve.load_state_dict(load_file(f"{W}/vector_estimator.safetensors"))
    for m in (voc, dp, te, ve):
        m.to(dev)
    st = load_file(f"{W}/cfg_tokens.safetensors")
    txt_sp, skey_sp, sval_sp = (st[k].to(dev) for k in ["text_special_token", "style_key_special_token", "style_value_special_token"])
    mean24, std24, nscale = voc.latent_mean.detach(), voc.latent_std.detach(), voc.normalizer_scale.detach()
    print(f"official latent stats: mean|avg|={mean24.abs().mean():.3f} std avg={std24.mean():.3f} scale={float(nscale)}")

    codec = BlueCodec.from_pretrained(f"{V}/hf/blue-codec", device=dev)
    print("blue-codec decoder same as official?",
          "unknown (different module)" if not hasattr(codec.decoder, "latent_mean") else "has stats")

    def to_x144(z24):
        zn = (z24 - mean24) / std24
        return compress_latents(zn, CCF) * nscale

    def ve_field(xt, emb, sttl, lm, tm, t, uncond=False):
        B = xt.shape[0]
        cs = torch.full((B,), float(t) * 1000.0, device=dev)
        ts = torch.full((B,), 1000.0, device=dev)
        if not uncond:
            return ve(xt, emb, sttl, lm, tm, cs, ts)
        saved = []
        for gi in range(4):
            mm = ve.main_blocks[gi * 7 + 5]; saved.append(mm.k_context.data.clone()); mm.k_context.data = skey_sp.clone()
        v = ve(xt, txt_sp.expand(B, 256, emb.shape[-1]).contiguous(), sval_sp.expand(B, -1, -1), lm, tm, cs, ts)
        for gi in range(4):
            ve.main_blocks[gi * 7 + 5].k_context.data = saved[gi]
        return v

    def synth(text, style, seed=0, steps=8, cfg_rate=3.0):
        tids, tm = proc([text], ["ar"])
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)  # noqa: E731
        tids, tm = T(tids), T(tm)
        sdp, sttl = T(style.dp), T(style.ttl)
        dur = (dp(tids, sdp, tm).reshape(-1) / 1.05).cpu().numpy()
        emb = te(tids, sttl, tm)
        wl = (dur * SR).astype(np.int64)
        lm = T(get_latent_mask(wl, BC, CCF))
        L = lm.shape[-1]
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(1, 144, L, device=dev, generator=g) * lm
        for s in range(steps):
            t = s / steps
            vc = ve_field(x, emb, sttl, lm, tm, t)
            vu = ve_field(x, emb, sttl, lm, tm, t, uncond=True)
            x = (x + (vc + cfg_rate * (vc - vu)) / steps) * lm
        wav = voc(x).reshape(-1)[: int(SR * dur[0])]
        return x, wav, (tids, tm, emb, sttl, lm)

    def fm_loss(x1, ctx, n=64, sig=1e-8, seed=0):
        tids, tm, emb, sttl, lm = ctx
        g = torch.Generator(device=dev).manual_seed(seed)
        tot = 0.0
        for i in range(n):
            t = (i + 0.5) / n
            x0 = torch.randn(x1.shape, device=dev, generator=g)
            xt = ((1 - (1 - sig) * t) * x0 + t * x1) * lm
            u = (x1 - (1 - sig) * x0) * lm
            v = ve_field(xt, emb, sttl, lm, tm, t)
            tot += float(((v - u) ** 2).sum() / (lm.sum() * 144))
        return tot / n

    def mel_l1(a, b):
        n = min(len(a), len(b))
        A = librosa.feature.melspectrogram(y=a[:n], sr=SR, n_fft=2048, hop_length=512, n_mels=128)
        B_ = librosa.feature.melspectrogram(y=b[:n], sr=SR, n_fft=2048, hop_length=512, n_mels=128)
        return float(np.abs(np.log(A + 1e-5) - np.log(B_ + 1e-5)).mean())

    proc = UnicodeProcessor(f"{onnx_dir}/unicode_indexer.json")
    style = load_voice_style([f"{V}/hf/supertonic-3/voice_styles/M1.json"])

    print("\n=== Arabic: latent cycle through blue-codec encoder")
    keep = []
    for i, text in enumerate(SENTS):
        x1, wav, ctx = synth(text, style, seed=i)
        z24 = codec.encode(wav[None])                       # [1, 24, T]
        x1h = to_x144(z24)
        L = min(x1h.shape[-1], x1.shape[-1])
        x1h = x1h[..., :L]
        xa, lm = x1[..., :L], ctx[4][..., :L]
        corr = float(torch.corrcoef(torch.stack([xa.flatten(), x1h.flatten()]))[0, 1])
        rel = float(((x1h - xa) * lm).norm() / (xa * lm).norm())
        if x1h.shape[-1] < x1.shape[-1]:
            x1h = F.pad(x1h, (0, x1.shape[-1] - x1h.shape[-1]), mode="replicate")
        wav_rt = voc(x1h * ctx[4]).reshape(-1)[: len(wav)]
        wav_blue = codec.decode(z24).reshape(-1)[: len(wav)]
        w, wr, wb = (a.float().cpu().numpy() for a in (wav, wav_rt, wav_blue))
        sf.write(f"{out}/ar{i}_orig.wav", w, SR)
        sf.write(f"{out}/ar{i}_blueenc_officialdec.wav", wr, SR)
        sf.write(f"{out}/ar{i}_blueenc_bluedec.wav", wb, SR)
        keep.append((x1, x1h, ctx))
        std_ratio = float(x1h[..., :L].std() / xa.std())
        print(f" ar{i}: corr(x1_hat,x1)={corr:.4f} rel_err={rel:.3f} std_ratio={std_ratio:.3f} "
              f"melL1 official-dec={mel_l1(w, wr):.3f} blue-dec={mel_l1(w, wb):.3f}")

    print("\n=== flow-matching loss of pretrained VE (lower = latent looks like what the model learned)")
    for i, (x1, x1h, ctx) in enumerate(keep):
        other = keep[(i + 1) % len(keep)][0]
        Lm = x1.shape[-1]
        other = F.pad(other, (0, max(0, Lm - other.shape[-1])))[..., :Lm] * ctx[4]
        noise = torch.randn_like(x1) * ctx[4]
        print(f" ar{i}: own-latent={fm_loss(x1, ctx):.4f} blue-recovered={fm_loss(x1h, ctx):.4f} "
              f"wrong-sentence={fm_loss(other, ctx):.4f} pure-noise={fm_loss(noise, ctx):.4f}")

    print("\n=== real human reference clips (non-Arabic): round trip")
    for p in sorted(glob.glob(f"{V}/hf/supertonic-3/audio_samples/*_reference.wav")):
        y, sr0 = sf.read(p, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if sr0 != SR:
            y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
        wt = torch.from_numpy(y).to(dev)[None]
        z24 = codec.encode(wt)
        x1h = to_x144(z24)
        wr = voc(x1h).reshape(-1)[: len(y)].cpu().numpy()
        wb = codec.decode(z24).reshape(-1)[: len(y)].cpu().numpy()
        name = os.path.basename(p).replace("_reference.wav", "")
        sf.write(f"{out}/human_{name}_orig.wav", y, SR)
        sf.write(f"{out}/human_{name}_blueenc_officialdec.wav", wr, SR)
        print(f" {name:8s} sr={sr0} melL1 official-dec={mel_l1(y, wr):.3f} blue-dec={mel_l1(y, wb):.3f} "
              f"latent std={float(x1h.std()):.3f}")
    vol.commit()
