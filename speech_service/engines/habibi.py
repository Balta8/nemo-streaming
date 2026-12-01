"""Habibi-TTS (F5-TTS, 24 kHz) with our bot-voice fine-tune: emotions and event tags.

F5-TTS speaks in the voice of a reference clip (ref_audio + its transcript ref_text), so a "voice" here is a
reference clip. Our fine-tune learned the bot voice and the tags; tags are written as private-use characters
(tags.json) and Arabic punctuation is mapped to Latin, exactly as in training (the vocab has no ، ؛ ؟).

Files, relative to `root` (the mounted Modal volume, /tts):
    ckpt        model.safetensors (EMA weights)
    vocab       vocab.txt (MSA vocab + 13 tag characters)
    tags        tags.json
    voices      [{"id", "title", "ref_audio", "ref_text" (file or text)}]

Quality = nfe_step (flow-matching steps). The studio's steps (4/8/16) map to nfe = steps * 4.
base_speed multiplies the requested speed (the base model speaks fast; 0.9 was picked by ear).
One GPU worker thread, like the Supertonic engine.
"""

import asyncio
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from speech_service.tts.base import Synthesis

logger = logging.getLogger(__name__)

HARAKAT = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TAG_RE = re.compile(r"<\s*([a-z -]+?)\s*>")


class HabibiEngine:
    def __init__(self, root: str = "/tts", ckpt: str = "habibi/model.safetensors", vocab: str = "habibi/vocab.txt",
                 tags: str = "habibi/tags.json", voices: Sequence[dict] = (), device: str = "cuda",
                 base_speed: float = 0.9, model_name: str = "F5TTS_v1_Base", **_ignored):
        self.p = lambda rel: rel if os.path.isabs(rel) else os.path.join(root, rel)
        self.ckpt, self.vocab, self.tags_path = ckpt, vocab, tags
        self.voice_specs = list(voices)
        self.device, self.base_speed, self.model_name = device, float(base_speed), model_name
        self.refs: Dict[str, tuple] = {}
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="habibi-gpu")
        self.sr = 24000

    def load(self) -> None:
        import torch
        from f5_tts.api import F5TTS

        t0 = time.time()
        self.torch = torch
        dev = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.tags = json.load(open(self.p(self.tags_path), encoding="utf-8"))
        self.vocab_chars = {line.rstrip("\n") for line in open(self.p(self.vocab), encoding="utf-8")}
        self.model = F5TTS(model=self.model_name, ckpt_file=self.p(self.ckpt), vocab_file=self.p(self.vocab), device=dev)
        for v in self.voice_specs:
            ref_text = v["ref_text"]
            if os.path.exists(self.p(ref_text)):
                ref_text = open(self.p(ref_text), encoding="utf-8").read().strip()
            self.refs[v["id"]] = (self.p(v["ref_audio"]), self.encode(ref_text))
        self.gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
        self._synth("أهلا وسهلا.", next(iter(self.refs)), 1.0, 16, 0)       # warm-up
        logger.info(f"habibi loaded on {self.gpu_name} in {time.time() - t0:.1f}s; voices {list(self.refs)}")

    def encode(self, text: str) -> str:
        """Same text encoding as training: no harakat, tags -> private-use chars, Arabic punctuation -> Latin."""
        t = HARAKAT.sub("", text)
        t = TAG_RE.sub(lambda m: self.tags.get(m[1].replace(" ", "-"), " "), t)
        t = t.replace("،", ",").replace("؛", ",").replace("؟", "?")
        return re.sub(r"\s+", " ", t).strip()

    def unsupported_chars(self, text: str) -> List[str]:
        enc = self.encode(text)
        return sorted({c for c in enc if c not in self.vocab_chars and not c.isspace()})

    def _synth(self, text: str, voice: str, speed: float, nfe: int, seed: Optional[int]):
        ref_audio, ref_text = self.refs[voice]
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav, sr, _ = self.model.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=self.encode(text), nfe_step=nfe,
                                      speed=speed * self.base_speed, seed=int(seed) if seed is not None else None,
                                      show_info=lambda *a, **k: None)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000
        wav = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1, 1)
        self.sr = sr
        return (wav * 32767).astype(np.int16), gen_ms

    async def synthesize(self, text: str, voice: str, speed: float, steps: int, seed: Optional[int]) -> Synthesis:
        queued = time.perf_counter()
        nfe = max(8, min(64, int(steps) * 4))

        def work():
            started = time.perf_counter()
            pcm, gen_ms = self._synth(text, voice, speed, nfe, seed)
            return pcm, (started - queued) * 1000, gen_ms

        pcm, queue_ms, gen_ms = await asyncio.get_running_loop().run_in_executor(self._gpu, work)
        # F5 runs its vocoder (Vocos) inside infer(): the whole time is reported as generation
        return Synthesis(pcm=pcm, queue_ms=queue_ms, gen_ms=gen_ms, vocoder_ms=0.0)

    def get_info(self) -> Dict[str, Any]:
        return {"device": self.gpu_name, "sample_rate": self.sr, "voices": list(self.refs), "base_speed": self.base_speed,
                "model": self.model_name, "nfe": "steps x 4"}
