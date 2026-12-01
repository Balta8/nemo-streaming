"""Shared helpers: exact PyTorch Supertonic 3 (yentur port) + latent utilities.

Everything runs inside Modal containers that mount the `supertonic-ar` volume at /vol.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

V = "/vol"
W = f"{V}/hf/omeryentur-v3-pt"
ONNX_DIR = f"{V}/hf/supertonic-3/onnx"
VOICES = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]
LANGS = ["ar", "en", "ko", "ja", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
         "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi"]


def _paths():
    for p in (f"{V}/repos/yentur-v3-pytorch", f"{V}/repos/supertonic/py", f"{V}/repos/blue-codec/src"):
        if p not in sys.path:
            sys.path.insert(0, p)
    _patch_relpos()


def _rel_embeddings(emb, seq_len, window):
    """Vectorized relative-position lookup: out[i, j] = emb[0, j - i + window//2] inside the window, else 0.
    Same result as the port's O(L^2) Python double loop (which made long texts ~20x slower)."""
    half = window // 2
    pos = torch.arange(seq_len, device=emb.device)
    rel = pos[None, :] - pos[:, None]                                   # [L, L] = j - i
    valid = (rel >= -half) & (rel <= half)
    out = emb[0][(rel + half).clamp(0, window - 1)]                     # [L, L, D]
    return out * valid[..., None].to(emb.dtype)


_PATCHED = False
_TEXT = {"lens": None, "max": None}


class text_lengths:
    """Context manager for BATCHED text-encoder / duration-predictor calls on padded text.

    Their ConvNeXt blocks replicate-pad the sequence edge. In a padded batch, a short sentence's edge sees the
    batch's zero padding instead of its own last token, so batched outputs differ from single-sentence
    (inference) outputs, and a fine-tune learns to depend on that (ft_bot_v1 spoke ~14% fast alone).
    Inside this context the padded tail is filled with each sentence's last valid frame before every
    symmetric pad, so batched == single. Lengths are in text tokens; the DP's +1 sentence token is handled."""

    def __init__(self, lens, max_len):
        self.lens, self.max_len = lens, max_len

    def __enter__(self):
        _TEXT["lens"], _TEXT["max"] = self.lens, self.max_len

    def __exit__(self, *a):
        _TEXT["lens"], _TEXT["max"] = None, None


def _fill_tail(x):
    lens, mx = _TEXT["lens"], _TEXT["max"]
    if lens is None:
        return x
    L = x.shape[-1]
    if L == mx:
        n = lens
    elif L == mx + 1:          # duration predictor prepends a sentence token
        n = lens + 1
    else:
        return x
    if bool((n >= L).all()):
        return x
    idx = torch.minimum(torch.arange(L, device=x.device)[None, :], (n - 1)[:, None])   # [B, L]
    return torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))


def _patch_relpos():
    """Replace the port's per-pair Python loops in the text encoder and duration predictor."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import models_base as mb
    except ImportError:
        return
    mb._orig_relpos = mb.RelPosAttention._get_relative_embeddings      # kept for parity tests
    mb._orig_dp_rel = mb.DurationPredictor._get_relative_embeddings
    mb.RelPosAttention._get_relative_embeddings = (
        lambda self, emb, seq_len: _rel_embeddings(emb, seq_len, self.rel_window)[None])
    mb.DurationPredictor._get_relative_embeddings = (
        lambda self, emb, seq_len: _rel_embeddings(emb, seq_len, self.window_size))
    mb.SymmetricPad1d.forward = (
        lambda self, x: F.pad(_fill_tail(x), (self.pad_left, self.pad_right), mode="replicate"))
    _PATCHED = True


class ST3:
    """Exact PyTorch Supertonic 3 (parity with ONNX verified in st_parity.py)."""

    def __init__(self, dev="cuda", voc_only=False):
        _paths()
        from safetensors.torch import load_file
        import supertonic_v3 as s3
        from helper import UnicodeProcessor

        self.dev = dev
        cfg = json.load(open(f"{ONNX_DIR}/tts.json"))
        self.SR = cfg["ae"]["sample_rate"]
        self.BC = cfg["ae"]["base_chunk_size"]
        self.CCF = cfg["ttl"]["chunk_compress_factor"]
        self.voc = s3.Vocoder().eval()
        self.voc.load_state_dict(load_file(f"{W}/vocoder.safetensors"))
        self.voc.to(dev).requires_grad_(False)
        self.mean24 = self.voc.latent_mean.detach()
        self.std24 = self.voc.latent_std.detach()
        self.nscale = self.voc.normalizer_scale.detach()
        if voc_only:
            return
        self.dp = s3.DurationPredictor(vocab_size=8322).eval()
        self.dp.load_state_dict(load_file(f"{W}/duration_predictor.safetensors"))
        self.te = s3.build_text_encoder()
        self.te.load_state_dict(load_file(f"{W}/text_encoder.safetensors"))
        self.ve = s3.build_vector_estimator()
        self.ve.load_state_dict(load_file(f"{W}/vector_estimator.safetensors"))
        for m in (self.dp, self.te, self.ve):
            m.to(dev).requires_grad_(False)
        st = load_file(f"{W}/cfg_tokens.safetensors")
        self.txt_sp, self.skey_sp, self.sval_sp = (
            st[k].to(dev) for k in ["text_special_token", "style_key_special_token", "style_value_special_token"])
        self.proc = UnicodeProcessor(f"{ONNX_DIR}/unicode_indexer.json")
        self.styles = {}
        for v in VOICES:
            d = json.load(open(f"{V}/hf/supertonic-3/voice_styles/{v}.json"))
            ttl = torch.tensor(d["style_ttl"]["data"], dtype=torch.float32).reshape(d["style_ttl"]["dims"])
            sdp = torch.tensor(d["style_dp"]["data"], dtype=torch.float32).reshape(d["style_dp"]["dims"])
            self.styles[v] = (ttl.to(dev), sdp.to(dev))

    # ---------------- latent space ----------------
    def to_x144(self, z24):
        """raw 24-ch latent (86 Hz) -> normalized compressed 144-ch latent the TTL works in."""
        _paths()
        from bluecodec.utils import compress_latents
        return compress_latents((z24 - self.mean24) / self.std24, self.CCF) * self.nscale

    # ---------------- text ----------------
    def text_ok(self, text, lang, vocab=8322):
        """True only if every char maps to a real id (the indexer uses -1 for unknown chars,
        which the official processor passes through silently and crashes the embedding)."""
        try:
            ids, _ = self.proc([text], [lang])
        except Exception:  # noqa: BLE001
            return False
        return bool(ids.min() >= 0 and ids.max() < vocab)

    def style(self, mix):
        """mix = (voice_a, voice_b, w) -> convex combination of two presets."""
        a, b, w = mix
        ta, da = self.styles[a]
        tb, db = self.styles[b]
        return (1 - w) * ta + w * tb, (1 - w) * da + w * db

    def context(self, text, lang, mix, speed=1.05):
        tids, tm = self.proc([text], [lang])
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(self.dev)  # noqa: E731
        tids, tm = T(tids), T(tm)
        sttl, sdp = self.style(mix)
        with torch.no_grad():
            dur = (self.dp(tids, sdp, tm).reshape(-1) / speed).float().cpu().numpy()
            emb = self.te(tids, sttl, tm)
        return dict(tids=tids, tm=tm, emb=emb, sttl=sttl, dur=dur)

    # ---------------- vector field / sampling ----------------
    def field(self, xt, ctx, t, uncond=False):
        B = xt.shape[0]
        cs = torch.full((B,), float(t) * 1000.0, device=self.dev)
        ts = torch.full((B,), 1000.0, device=self.dev)
        lm, tm, emb, sttl = ctx["lm"], ctx["tm"], ctx["emb"], ctx["sttl"]
        if not uncond:
            return self.ve(xt, emb, sttl, lm, tm, cs, ts)
        saved = []
        for gi in range(4):
            mm = self.ve.main_blocks[gi * 7 + 5]
            saved.append(mm.k_context.data.clone())
            mm.k_context.data = self.skey_sp.clone()
        try:
            return self.ve(xt, self.txt_sp.expand(B, 256, emb.shape[-1]).contiguous(),
                           self.sval_sp.expand(B, -1, -1), lm, tm, cs, ts)
        finally:
            for gi in range(4):
                self.ve.main_blocks[gi * 7 + 5].k_context.data = saved[gi]

    @torch.no_grad()
    def synth(self, text, lang, mix, speed=1.05, steps=8, cfg_rate=3.0, seed=0):
        _paths()
        from helper import get_latent_mask
        ctx = self.context(text, lang, mix, speed)
        wl = (ctx["dur"] * self.SR).astype(np.int64)
        ctx["lm"] = torch.from_numpy(get_latent_mask(wl, self.BC, self.CCF)).to(self.dev)
        L = ctx["lm"].shape[-1]
        g = torch.Generator(device=self.dev).manual_seed(seed)
        x = torch.randn(1, 144, L, device=self.dev, generator=g) * ctx["lm"]
        for s in range(steps):
            t = s / steps
            vc = self.field(x, ctx, t)
            vu = self.field(x, ctx, t, uncond=True)
            x = (x + (vc + cfg_rate * (vc - vu)) / steps) * ctx["lm"]
        Lv = int(ctx["lm"].sum())
        x = x[..., :Lv]
        wav = self.voc(x).reshape(-1)            # exactly Lv * 3072 samples
        return x[0], wav, ctx

    @torch.no_grad()
    def fm_loss(self, x1, ctx, n=32, sig=1e-8, seed=0):
        """Flow-matching loss of the pretrained VE for target latent x1 [144, L] (masked mean)."""
        x1 = x1[None] if x1.dim() == 2 else x1
        L = x1.shape[-1]
        c = dict(ctx)
        c["lm"] = torch.ones(1, 1, L, device=self.dev)
        g = torch.Generator(device=self.dev).manual_seed(seed)
        tot = 0.0
        for i in range(n):
            t = (i + 0.5) / n
            x0 = torch.randn(x1.shape, device=self.dev, generator=g)
            xt = (1 - (1 - sig) * t) * x0 + t * x1
            u = x1 - (1 - sig) * x0
            v = self.field(xt, c, t)
            tot += float(((v - u) ** 2).mean())
        return tot / n


def mel_l1_np(a, b, sr=44100):
    import librosa
    n = min(len(a), len(b))
    A = librosa.feature.melspectrogram(y=a[:n], sr=sr, n_fft=2048, hop_length=512, n_mels=128)
    B = librosa.feature.melspectrogram(y=b[:n], sr=sr, n_fft=2048, hop_length=512, n_mels=128)
    return float(np.abs(np.log(A + 1e-5) - np.log(B + 1e-5)).mean())


class MultiResMel(torch.nn.Module):
    """Multi-resolution log-mel L1 (torch, differentiable)."""

    def __init__(self, sr=44100, cfgs=((512, 128, 64), (1024, 256, 128), (2048, 512, 128))):
        super().__init__()
        import torchaudio.transforms as T
        self.ms = torch.nn.ModuleList([
            T.MelSpectrogram(sample_rate=sr, n_fft=n, win_length=n, hop_length=h, n_mels=m, power=1.0)
            for n, h, m in cfgs])

    def forward(self, y_hat, y):
        loss = 0.0
        for m in self.ms:
            loss = loss + F.l1_loss(torch.log(m(y_hat).clamp(min=1e-5)), torch.log(m(y).clamp(min=1e-5)))
        return loss / len(self.ms)
