"""Supertonic 3 inference (PyTorch) with the Arabic fine-tune.

Supertonic 3 = text encoder + duration predictor + flow-matching vector estimator (with classifier-free
guidance) + vocoder, 44.1 kHz, character input. A voice is a style: style_ttl [1,50,256] + style_dp [1,8,16].

Files, all relative to `root` (normally the mounted Modal volume `supertonic-ar` at /tts):
    code_dirs       the PyTorch port (supertonic_v3.py, models_base.py) + Supertonic's helper.py
    stock_weights   stock .safetensors (vocoder, duration_predictor, text_encoder, vector_estimator, cfg_tokens)
    onnx_dir        tts.json + unicode_indexer.json (config and character table)
    styles_dir      the preset voices (M1 ... F5 .json)
    ttl, vocoder    our fine-tuned weights, loaded over the stock ones (te.* / ve.* / dp.* and the vocoder)

Two fixes to the port are applied at load (both keep outputs identical):
    - relative-position tables built without a Python O(L^2) loop (about 1000x faster on long text)
    - nothing batched here, so the padding issue fixed for training does not arise at inference

All GPU work runs on one worker thread, so requests queue instead of fighting over the GPU; the time a
request waited is reported as queue_ms.
"""

import asyncio
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from speech_service.tts.base import Synthesis

logger = logging.getLogger(__name__)


def _patch_relpos(mb) -> None:
    import torch

    def rel(emb, seq_len, window):
        half = window // 2
        pos = torch.arange(seq_len, device=emb.device)
        r = pos[None, :] - pos[:, None]
        valid = (r >= -half) & (r <= half)
        return emb[0][(r + half).clamp(0, window - 1)] * valid[..., None].to(emb.dtype)

    if getattr(mb, "_speech_service_patched", False):
        return
    mb.RelPosAttention._get_relative_embeddings = lambda self, emb, n: rel(emb, n, self.rel_window)[None]
    mb.DurationPredictor._get_relative_embeddings = lambda self, emb, n: rel(emb, n, self.window_size)
    mb._speech_service_patched = True


class SupertonicEngine:
    def __init__(self, root: str = "/tts", ttl: str = "", vocoder: str = "",
                 voices: Sequence[dict] = (), device: str = "cuda", cfg: float = 3.0, lang: str = "ar",
                 code_dirs: Sequence[str] = ("repos/yentur-v3-pytorch", "repos/supertonic/py"),
                 stock_weights: str = "hf/omeryentur-v3-pt", onnx_dir: str = "hf/supertonic-3/onnx",
                 styles_dir: str = "hf/supertonic-3/voice_styles", **_ignored):
        self.root = root
        self.p = lambda rel: rel if os.path.isabs(rel) else os.path.join(root, rel)
        self.ttl_path, self.vocoder_path = ttl, vocoder
        self.voice_specs = list(voices)
        self.device, self.cfg, self.lang = device, float(cfg), lang
        self.code_dirs, self.stock_weights = code_dirs, stock_weights
        self.onnx_dir, self.styles_dir = onnx_dir, styles_dir
        self.styles: Dict[str, Any] = {}
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-gpu")
        self._char_ok: Dict[str, bool] = {}
        self._char_lock = threading.Lock()

    # ───────────────────────── loading ─────────────────────────
    def load(self) -> None:
        import torch
        from safetensors.torch import load_file

        for d in self.code_dirs:
            d = self.p(d)
            if not os.path.isdir(d):
                raise FileNotFoundError(f"Supertonic code directory not found: {d}")
            if d not in sys.path:
                sys.path.insert(0, d)
        import models_base as mb
        import supertonic_v3 as s3
        from helper import UnicodeProcessor, get_latent_mask
        _patch_relpos(mb)
        self.get_latent_mask = get_latent_mask
        self.torch = torch

        t0 = time.time()
        cfg = json.load(open(self.p(f"{self.onnx_dir}/tts.json")))
        self.sr = cfg["ae"]["sample_rate"]
        self.bc, self.ccf = cfg["ae"]["base_chunk_size"], cfg["ttl"]["chunk_compress_factor"]
        W = self.p(self.stock_weights)
        dev = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.dev = dev
        self.voc = s3.Vocoder().eval(); self.voc.load_state_dict(load_file(f"{W}/vocoder.safetensors"))
        self.dp = s3.DurationPredictor(vocab_size=8322).eval(); self.dp.load_state_dict(load_file(f"{W}/duration_predictor.safetensors"))
        self.te = s3.build_text_encoder().eval(); self.te.load_state_dict(load_file(f"{W}/text_encoder.safetensors"))
        self.ve = s3.build_vector_estimator().eval(); self.ve.load_state_dict(load_file(f"{W}/vector_estimator.safetensors"))
        if self.ttl_path:
            sd = load_file(self.p(self.ttl_path))
            for name, m in (("te", self.te), ("ve", self.ve), ("dp", self.dp)):
                m.load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")})
        if self.vocoder_path:
            self.voc.load_state_dict(load_file(self.p(self.vocoder_path)))
        for m in (self.voc, self.dp, self.te, self.ve):
            m.to(dev).requires_grad_(False)
        tok = load_file(f"{W}/cfg_tokens.safetensors")
        self.txt_sp, self.skey_sp, self.sval_sp = (tok[k].to(dev) for k in
                                                   ("text_special_token", "style_key_special_token", "style_value_special_token"))
        self.kctx = [self.ve.main_blocks[g * 7 + 5] for g in range(4)]
        self.proc = UnicodeProcessor(self.p(f"{self.onnx_dir}/unicode_indexer.json"))
        for v in self.voice_specs:
            path = self.p(v["style"]) if v.get("style") else self.p(f"{self.styles_dir}/{v['preset']}.json")
            d = json.load(open(path))
            T = lambda k: torch.tensor(d[k]["data"], dtype=torch.float32).reshape(d[k]["dims"]).to(dev)  # noqa: E731
            self.styles[v["id"]] = (T("style_ttl"), T("style_dp"))
        self.gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
        self._synth("أهلا وسهلا.", next(iter(self.styles)), 1.0, 4, 0)      # warm-up: kernels compile now
        logger.info(f"supertonic loaded on {self.gpu_name} in {time.time() - t0:.1f}s; voices {list(self.styles)}")

    # ───────────────────────── text ─────────────────────────
    def unsupported_chars(self, text: str) -> List[str]:
        bad = []
        for c in sorted(set(text)):
            with self._char_lock:
                ok = self._char_ok.get(c)
            if ok is None:
                try:
                    ids, _ = self.proc([c if c.strip() else "a" + c + "a"], [self.lang])
                    ok = bool(ids.min() >= 0 and ids.max() < 8322)
                except Exception:
                    ok = False
                with self._char_lock:
                    self._char_ok[c] = ok
            if not ok:
                bad.append(c)
        return bad

    # ───────────────────────── synthesis ─────────────────────────
    def _field(self, x, emb, sttl, lm, tm, t, uncond):
        torch = self.torch
        B = x.shape[0]
        cs, ts = torch.full((B,), float(t) * 1000.0, device=self.dev), torch.full((B,), 1000.0, device=self.dev)
        if not uncond:
            return self.ve(x, emb, sttl, lm, tm, cs, ts)
        saved = [m.k_context.data.clone() for m in self.kctx]
        for m in self.kctx:
            m.k_context.data = self.skey_sp.clone()
        try:
            return self.ve(x, self.txt_sp.expand(B, 256, emb.shape[-1]).contiguous(), self.sval_sp.expand(B, -1, -1),
                           lm, tm, cs, ts)
        finally:
            for m, s in zip(self.kctx, saved):
                m.k_context.data = s

    def _sync(self) -> float:
        if self.dev == "cuda":
            self.torch.cuda.synchronize()
        return time.perf_counter()

    def _synth(self, text: str, voice: str, speed: float, steps: int, seed: Optional[int]):
        torch = self.torch
        with torch.inference_mode():
            sttl, sdp = self.styles[voice]
            t0 = self._sync()
            ids, tm = self.proc([text], [self.lang])
            ids = torch.from_numpy(np.ascontiguousarray(ids)).to(self.dev)
            tm = torch.from_numpy(np.ascontiguousarray(tm)).to(self.dev)
            dur = (self.dp(ids, sdp, tm).reshape(-1) / speed).float().cpu().numpy()
            emb = self.te(ids, sttl, tm)
            lm = torch.from_numpy(self.get_latent_mask((dur * self.sr).astype(np.int64), self.bc, self.ccf)).to(self.dev)
            g = torch.Generator(device=self.dev)
            g.manual_seed(int(seed) if seed is not None else int(torch.seed() % (2 ** 31)))
            x = torch.randn(1, 144, lm.shape[-1], device=self.dev, generator=g) * lm
            for s in range(steps):
                vc = self._field(x, emb, sttl, lm, tm, s / steps, False)
                vu = self._field(x, emb, sttl, lm, tm, s / steps, True)
                x = (x + (vc + self.cfg * (vc - vu)) / steps) * lm
            x = x[..., : int(lm.sum())]
            t1 = self._sync()
            wav = self.voc(x).reshape(-1).float().clamp(-1, 1).cpu().numpy()
            t2 = self._sync()
        return (wav * 32767).astype(np.int16), (t1 - t0) * 1000, (t2 - t1) * 1000

    async def synthesize(self, text: str, voice: str, speed: float, steps: int, seed: Optional[int]) -> Synthesis:
        queued = time.perf_counter()

        def work():
            started = time.perf_counter()
            pcm, gen_ms, voc_ms = self._synth(text, voice, speed, steps, seed)
            return pcm, (started - queued) * 1000, gen_ms, voc_ms

        pcm, queue_ms, gen_ms, voc_ms = await asyncio.get_running_loop().run_in_executor(self._gpu, work)
        return Synthesis(pcm=pcm, queue_ms=queue_ms, gen_ms=gen_ms, vocoder_ms=voc_ms)

    def get_info(self) -> Dict[str, Any]:
        return {"device": self.gpu_name, "sample_rate": self.sr, "cfg": self.cfg, "voices": list(self.styles),
                "fine_tuned": bool(self.ttl_path), "vocoder_fine_tuned": bool(self.vocoder_path)}
