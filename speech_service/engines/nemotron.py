"""
Nemotron 3.5 ASR streaming backend — native cache-aware streaming (NeMo).

How it streams (the recommended way for cache-aware FastConformer models):
  * Every connection keeps its own encoder caches + RNN-T hypothesis. Each
    (right + 1) x 80 ms of new audio is processed ONCE; nothing is re-decoded.
  * All connections share one GPU worker. Chunks that are ready at the same
    time are stacked into one batched conformer_stream_step() call, so many
    calls cost little more GPU time than one (this is what gives concurrency).
  * The language prompt is fixed to Arabic (target_lang) and language tags
    are stripped, as in NeMo's streaming script.
  * Text is pushed as "interim" after every step that changes it. A Silero VAD
    on the same audio decides when a sentence ended: after
    NEMO_ENDPOINT_SILENCE_MS of silence the words since the last final are sent
    as "final". Encoder caches and the RNN-T hypothesis run for the whole call.

Feature extraction follows NeMo's cache-aware microphone demo: each chunk is
turned into log-mels on its own and prefixed with the last
pre_encode_cache_size frames of the previous chunk.

Needs: nemo_toolkit[asr] (recent main, with Nemotron 3.5 support), a CUDA GPU.
"""

import asyncio
import contextlib
import copy
import logging
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Awaitable, Deque, Dict, List, Optional

import numpy as np

from speech_service.core.audio import int16_to_float32, resample
from speech_service.core.metrics import metrics
from speech_service.core.vad import StatefulVAD

logger = logging.getLogger(__name__)

SR = 16000
ENCODER_STEP_MS = 80
_LANG_TAG = re.compile(r"<[a-z]{2,3}(-[A-Za-z]{2,4})?>")


@dataclass(frozen=True)
class NemotronConfig:
    model_name: str
    att_context: tuple          # (left, right)
    lang: str = "ar-AR"
    max_batch: int = 64
    endpoint_silence_ms: int = 500
    device: str = "cuda"
    amp: str = "bf16"           # "bf16", "fp16" or "none" (autocast for the streaming step)


@dataclass
class _Step:
    audio: np.ndarray           # audio window for this chunk's frames (see _FrameSlicer)
    t_arrival: float            # wall time the last sample of this window arrived
    audio_end_s: float          # stream position (s) at the end of this window


class _FrameSlicer:
    """
    Cuts a growing 16 kHz signal into audio windows whose log-mel frames are exactly the
    frames the preprocessor would give for the whole signal.

    Computing features on each chunk alone is wrong at the chunk edges: the STFT pads the
    window with reflected audio, so the first and last frames of every chunk are made from
    audio that was never spoken (2 of 8 frames at 80 ms). Each window here therefore starts
    `pad` frames early and ends half an FFT window after the chunk's last frame centre;
    the step keeps frames [pad, pad + chunk_frames) only. Cost: n_fft/2 samples (16 ms) of
    extra latency.
    """

    def __init__(self, hop: int, half_fft: int, chunk_frames: int, pad_frames: int):
        self.hop, self.half, self.C, self.P = hop, half_fft, chunk_frames, pad_frames
        self.buf = np.empty(0, dtype=np.float32)
        self.buf_start = 0          # global sample index of buf[0]
        self.total = 0              # samples received
        self.k = 0                  # next global frame to emit

    def push(self, audio: np.ndarray) -> list:
        """Returns [(window, end_sample)] for every chunk that is now complete."""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32, copy=False)])
        self.total += len(audio)
        out = []
        while True:
            k0, k1 = self.k, self.k + self.C
            end = (k1 - 1) * self.hop + self.half + 1
            if self.total < end:
                break
            start = (k0 - self.P) * self.hop
            out.append((self._slice(start, end), end))
            self.k = k1
        keep_from = max(0, (self.k - self.P) * self.hop)
        if keep_from > self.buf_start:
            self.buf = self.buf[keep_from - self.buf_start:]
            self.buf_start = keep_from
        return out

    def _slice(self, start: int, end: int) -> np.ndarray:
        lead = max(0, self.buf_start - start)          # only before the first sample of the call
        a = self.buf[max(0, start - self.buf_start): end - self.buf_start]
        return np.concatenate([np.zeros(lead, dtype=np.float32), a]) if lead else a.copy()


class NemotronBackend:
    NATIVE_STREAMING = True

    def __init__(self, cfg: NemotronConfig):
        self.cfg = cfg
        self.model = None
        self.preprocessor = None
        self.device = None
        left, right = cfg.att_context
        self.chunk_ms = (right + 1) * ENCODER_STEP_MS
        self.hop = self.half_fft = self.pad_frames = self.chunk_frames = None
        self.frame_off = 0
        self.pre_cache_frames = None
        self.feat_in = None
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nemo-gpu")
        self._gpu_lock = threading.Lock()
        self._streams: List["NemotronStream"] = []
        self._wake: Optional[asyncio.Event] = None
        self._loop_task: Optional[asyncio.Task] = None

    # ───────────────────────────── model ─────────────────────────────
    def load_model(self) -> None:
        import torch
        import nemo.collections.asr as nemo_asr
        from omegaconf import open_dict

        self.device = "cuda" if torch.cuda.is_available() and self.cfg.device == "cuda" else "cpu"
        logger.info(f"Loading {self.cfg.model_name} on {self.device} ...")
        m = self._load_weights(nemo_asr, self.cfg.model_name)
        m.eval()

        left, right = self.cfg.att_context
        all_ctx = getattr(m.encoder, "att_context_size_all", None)
        supported = [list(map(int, c)) for c in all_ctx] if all_ctx is not None else []
        if supported and [left, right] not in supported:
            raise ValueError(f"att_context_size=[{left},{right}] is not supported by this model; "
                             f"use one of {supported} (chunk = (right+1) x 80 ms)")
        if hasattr(m.encoder, "set_default_att_context_size"):
            m.encoder.set_default_att_context_size([left, right])
        m.encoder.setup_streaming_params()

        # RNN-T decoding set up for streaming, as NeMo's streaming script and mic demo do:
        # partial hypotheses carried between steps, no fused joint batching.
        dcfg = copy.deepcopy(m.cfg.decoding)
        with open_dict(dcfg):
            dcfg.strategy = "greedy_batch"
            dcfg.preserve_alignments = False
            dcfg.fused_batch_size = -1
            if dcfg.get("greedy") is not None:
                dcfg.greedy.max_symbols = 10
                # CUDA-graph decoding is tuned for one fixed batch; ours changes every step
                dcfg.greedy.use_cuda_graph_decoder = False
        m.change_decoding_strategy(dcfg)

        if hasattr(m, "set_inference_prompt"):
            m.set_inference_prompt(self.cfg.lang)
        else:
            logger.warning("Model has no set_inference_prompt(); language prompt not set")
        try:
            m.decoding.set_strip_lang_tags(True)
        except Exception:
            pass   # older NeMo: tags are stripped with a regex below

        pcfg = copy.deepcopy(m._cfg.preprocessor)
        self.model_normalize = str(pcfg.get("normalize", "NA"))
        # The model was trained on features normalized per channel over the whole utterance.
        # A live stream has no whole utterance, so normalize online instead: raw log-mels from
        # the preprocessor, then each call's running per-channel mean/std (see _normalize).
        self.online_norm = self.model_normalize.lower() == "per_feature"
        with open_dict(pcfg):
            pcfg.dither = 0.0
            pcfg.pad_to = 0
            if self.online_norm:
                pcfg.normalize = "NA"
        if self.model_normalize.lower() not in ("per_feature", "na", "none", "null", ""):
            logger.warning(f"Preprocessor normalize={self.model_normalize} is not handled online; "
                           "features are used as the preprocessor returns them")
        self.preprocessor = m.from_config_dict(pcfg).to(self.device).eval()
        self.feat_in = int(pcfg.features)

        pre = m.encoder.streaming_cfg.pre_encode_cache_size
        self.pre_cache_frames = int(pre[1] if isinstance(pre, (list, tuple)) else pre)

        self.hop = int(round(float(pcfg.window_stride) * SR))
        n_fft = pcfg.get("n_fft") or 2 ** int(np.ceil(np.log2(float(pcfg.window_size) * SR)))
        self.half_fft = int(n_fft) // 2
        self.pad_frames = self.half_fft // self.hop + 2
        self.chunk_frames = self.chunk_ms * SR // 1000 // self.hop
        self.model = m
        self._check_features()
        self._debug_steps = 0   # set when a live call opens (warm-up steps are not logged)
        logger.info(f"[nemo debug] streaming_cfg={m.encoder.streaming_cfg}")
        logger.info(f"✅ Nemotron ready: att_context=[{left},{right}] chunk={self.chunk_ms}ms "
                    f"pre_encode_cache={self.pre_cache_frames} frames model_normalize={self.model_normalize} "
                    f"online_norm={self.online_norm} "
                    f"amp={self.cfg.amp} decoding={dcfg.strategy}")

    def _load_weights(self, nemo_asr, ref: str):
        """`ref` is a .nemo file, a folder holding one (e.g. a downloaded HF repo), or a
        pretrained name that NeMo downloads itself."""
        from pathlib import Path
        p = Path(ref)
        if p.is_dir():
            hits = sorted(p.rglob("*.nemo"))
            if len(hits) != 1:
                raise FileNotFoundError(f"expected one .nemo in {p}, found {[h.name for h in hits]}")
            p = hits[0]
        if p.is_file():
            logger.info(f"Restoring {p}")
            return nemo_asr.models.ASRModel.restore_from(str(p), map_location=self.device)
        return nemo_asr.models.ASRModel.from_pretrained(ref, map_location=self.device)

    def new_slicer(self) -> _FrameSlicer:
        return _FrameSlicer(self.hop, self.half_fft, self.chunk_frames, self.pad_frames)

    def _window_feats(self, windows: List[np.ndarray]):
        """Log-mels for each window, keeping only the chunk's own frames."""
        import torch
        sig = torch.from_numpy(np.stack(windows)).to(self.device)
        sig_len = torch.full((len(windows),), sig.shape[1], device=self.device, dtype=torch.long)
        feats, _ = self.preprocessor(input_signal=sig, length=sig_len)
        a = self.pad_frames + self.frame_off
        return feats[:, :, a:a + self.chunk_frames]

    def _check_features(self):
        """Compare windowed features with whole-signal features on 4 s of test audio and log it."""
        import torch
        rng = np.random.default_rng(0)
        t = np.arange(4 * SR) / SR
        audio = (0.1 * rng.standard_normal(len(t)) + 0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        with torch.inference_mode():
            sig = torch.from_numpy(audio)[None].to(self.device)
            full, _ = self.preprocessor(input_signal=sig, length=torch.tensor([len(audio)], device=self.device))
            wins = self.new_slicer().push(audio)
            best = None
            for off in range(-self.pad_frames, 2):       # windows hold pad + chunk + 1 frames
                self.frame_off = off
                diffs = []
                for i, (w, _) in enumerate(wins):
                    k0 = i * self.chunk_frames
                    if k0 < self.pad_frames or k0 + self.chunk_frames > full.shape[-1]:
                        continue
                    f = self._window_feats([w])[0]
                    if f.shape[-1] != self.chunk_frames:
                        diffs = []
                        break
                    diffs.append(float((f - full[0, :, k0:k0 + self.chunk_frames]).abs().max()))
                d = max(diffs) if diffs else float("nan")
                if best is None or d < best[1]:
                    best = (off, d)
            self.frame_off = best[0]
        logger.info(f"[nemo check] windowed vs whole-signal log-mel: max diff = {best[1]:.2e} "
                    f"(frame_off={best[0]}, hop={self.hop}, half_fft={self.half_fft}, pad={self.pad_frames}, "
                    f"chunk_frames={self.chunk_frames}); near 0 means identical features")

    def get_info(self) -> Dict[str, str]:
        return {"backend": "nemotron", "model_path": self.cfg.model_name,
                "device": str(self.device or "not loaded"),
                "att_context": f"{self.cfg.att_context[0]},{self.cfg.att_context[1]}",
                "chunk_ms": str(self.chunk_ms), "lang": self.cfg.lang}

    # ─────────────────────── one batched streaming step ───────────────────────
    def _initial_state(self):
        import torch
        c_ch, c_t, c_len = self.model.encoder.get_initial_cache_state(batch_size=1)
        pre = torch.zeros((1, self.feat_in, self.pre_cache_frames), device=self.device)
        zeros = torch.zeros(self.feat_in, device=self.device, dtype=torch.float64)
        return {"c_ch": c_ch, "c_t": c_t, "c_len": c_len, "pre": pre, "hyp": None, "pred": None,
                "n_sum": zeros.clone(), "n_sq": zeros.clone(), "n_cnt": 0}

    def _normalize(self, states: List[dict], feats):
        """Per-channel normalization with each call's running mean/std (NeMo's per_feature
        formula: unbiased std + 1e-5), updated with this chunk's frames first."""
        import torch
        x = feats.double()
        means, stds = [], []
        for i, s in enumerate(states):
            s["n_sum"] += x[i].sum(-1)
            s["n_sq"] += (x[i] * x[i]).sum(-1)
            s["n_cnt"] += x.shape[-1]
            n = s["n_cnt"]
            mean = s["n_sum"] / n
            var = (s["n_sq"] - n * mean * mean) / max(1, n - 1)
            means.append(mean)
            stds.append(torch.sqrt(torch.clamp(var, min=0)) + 1e-5)
        mean = torch.stack(means)[:, :, None]
        std = torch.stack(stds)[:, :, None]
        return ((x - mean) / std).to(feats.dtype)

    def _step_batch(self, states: List[dict], audios: List[np.ndarray]) -> List[str]:
        """Run one conformer_stream_step for B streams (all fresh or all continuing). GPU thread only."""
        import torch

        amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.cfg.amp)
        autocast = (torch.autocast("cuda", dtype=amp) if amp is not None and self.device == "cuda"
                    else contextlib.nullcontext())
        with self._gpu_lock, torch.inference_mode(), autocast:
            B = len(states)
            feats = self._window_feats(audios)
            if self.online_norm:
                feats = self._normalize(states, feats)

            pre = torch.cat([s["pre"] for s in states], dim=0)
            feats = torch.cat([pre, feats], dim=-1)
            # every frame is real audio: pre-encode cache + this chunk's frames
            feat_len = torch.full((B,), feats.shape[-1], device=feats.device, dtype=torch.long)

            fresh = states[0]["hyp"] is None
            out = self.model.conformer_stream_step(
                processed_signal=feats,
                processed_signal_length=feat_len,
                cache_last_channel=torch.cat([s["c_ch"] for s in states], dim=1),
                cache_last_time=torch.cat([s["c_t"] for s in states], dim=1),
                cache_last_channel_len=torch.cat([s["c_len"] for s in states], dim=0),
                keep_all_outputs=False,
                previous_hypotheses=None if fresh else [s["hyp"] for s in states],
                previous_pred_out=None if fresh else [s["pred"] for s in states],
                drop_extra_pre_encoded=None,
                return_transcription=True,
            )
            pred, texts, c_ch, c_t, c_len, best = out
            if self._debug_steps > 0:
                self._debug_steps -= 1
                try:
                    t0 = texts[0] if texts is not None and len(texts) else None
                    ys = getattr(best[0], "y_sequence", None) if best is not None and len(best) else None
                    logger.info(f"[nemo debug] B={B} feats={tuple(feats.shape)} feat_len={feat_len.tolist()} "
                                f"text_type={type(t0).__name__} text={getattr(t0, 'text', t0)!r} "
                                f"tokens={None if ys is None else len(ys)}")
                except Exception as e:
                    logger.info(f"[nemo debug] could not log step: {e}")

            new_pre = feats[:, :, -self.pre_cache_frames:]
            result = []
            for i, s in enumerate(states):
                s["c_ch"] = c_ch[:, i:i + 1].contiguous()
                s["c_t"] = c_t[:, i:i + 1].contiguous()
                s["c_len"] = c_len[i:i + 1].contiguous()
                s["pre"] = new_pre[i:i + 1].contiguous()
                s["hyp"] = best[i] if best is not None else None
                s["pred"] = pred[i] if pred is not None else None
                t = texts[i]
                t = t.text if hasattr(t, "text") else (t if isinstance(t, str) else "")
                result.append(_LANG_TAG.sub(" ", t or "").strip())
            return result

    # ─────────────────────── offline use (file upload, warm-up) ───────────────────────
    def transcribe(self, audio_data: np.ndarray) -> str:
        """Offline decoding of one piece of audio (<= ~20 s) through the streaming path."""
        if self.model is None:
            self.load_model()
        start = time.time()
        audio = audio_data.astype(np.float32, copy=False)
        slicer, state, text = self.new_slicer(), self._initial_state(), ""
        # trailing silence flushes the last chunk (and the encoder's look-ahead)
        tail = np.zeros(2 * self.chunk_frames * self.hop + self.half_fft, dtype=np.float32)
        for window, _ in slicer.push(audio) + slicer.push(tail):
            text = self._step_batch([state], [window])[0]
        return text

    # ─────────────────────── live streams ───────────────────────
    def create_stream(self, send: Callable[[dict], Awaitable[None]], input_rate: int = 48000):
        if self.model is None:
            self.load_model()
        # ASR_NEMO_DEBUG=1 logs the first steps of each new call
        self._debug_steps = 60 if os.getenv("ASR_NEMO_DEBUG") else 0
        if self._wake is None:
            self._wake = asyncio.Event()
            self._loop_task = asyncio.create_task(self._scheduler())
        s = NemotronStream(self, send, input_rate)
        self._streams.append(s)
        return s

    def _remove(self, s: "NemotronStream"):
        if s in self._streams:
            self._streams.remove(s)

    async def _scheduler(self):
        """Dynamic batching: whatever chunks are ready go in the next GPU step."""
        loop = asyncio.get_running_loop()
        while True:
            await self._wake.wait()
            self._wake.clear()
            while True:
                ready = [s for s in self._streams if s.pending and not s.busy]
                if not ready:
                    break
                ready.sort(key=lambda s: s.pending[0].t_arrival)
                ready = ready[: self.cfg.max_batch]
                for group in ([s for s in ready if s.state["hyp"] is None],
                              [s for s in ready if s.state["hyp"] is not None]):
                    if not group:
                        continue
                    steps = [s.pending.popleft() for s in group]
                    for s in group:
                        s.busy = True
                    t0 = time.time()
                    try:
                        texts = await loop.run_in_executor(
                            self._gpu, self._step_batch, [s.state for s in group], [st.audio for st in steps])
                    except Exception as e:
                        logger.error(f"❌ Nemotron step failed: {e}", exc_info=True)
                        texts = [None] * len(group)
                    dt = time.time() - t0
                    metrics.observe("compute_ms", dt * 1000)
                    metrics.observe("batch_size", len(group))
                    metrics.add("compute_s", dt)
                    metrics.add("audio_s", len(group) * self.chunk_ms / 1000)
                    rtf = dt / (self.chunk_ms / 1000)          # one step covers one chunk per stream
                    for s, st, text in zip(group, steps, texts):
                        metrics.observe("queue_ms", (t0 - st.t_arrival) * 1000)
                        s.busy = False
                        if text is not None:
                            try:
                                await s.on_step(st, text, rtf)
                            except Exception as e:   # one broken call must not stop the others
                                logger.warning(f"⚠️ stream update failed: {e}")


class NemotronStream:
    """Per-connection state: audio buffering, VAD endpointing, messages."""

    def __init__(self, engine: NemotronBackend, send, input_rate: int):
        self.engine = engine
        self.send = send
        self.input_rate = input_rate
        self.state = engine._initial_state()
        self.pending: Deque[_Step] = deque()
        self.busy = False
        self.slicer = engine.new_slicer()
        self.pos_s = 0.0                     # seconds of audio received (16 kHz timeline)
        self.vad = StatefulVAD()
        self.speaking = False
        self.speech_end_pos: Optional[float] = None   # stream position where silence started
        self.speech_end_t: Optional[float] = None     # wall time silence was detected
        self.eos_reported = True
        self.text = ""                       # running text of the current sentence
        self.sent_text = ""
        self.words: list = []                # whole-stream transcript (the hypothesis keeps growing)
        self.committed = 0                   # words already sent as finals
        self.closed = False
        self.t_speech_start: Optional[float] = None    # wall time VAD heard speech begin
        self.first_pending = False                      # waiting for this sentence's first text

    async def feed(self, raw_bytes: bytes):
        now = time.time()
        audio = resample(int16_to_float32(raw_bytes), self.input_rate, SR)
        self.pos_s += len(audio) / SR

        was = self.speaking
        self.speaking = self.vad.process_chunk(audio)
        if self.speaking and not was:
            self.speech_end_pos = None
            self.eos_reported = False
            self.t_speech_start, self.first_pending = now, True
            await self.send({"type": "speech_start"})
        elif was and not self.speaking:
            self.speech_end_pos, self.speech_end_t = self.pos_s, now
            await self.send({"type": "speech_end"})

        for window, end_sample in self.slicer.push(audio):
            self.pending.append(_Step(window, now, end_sample / SR))
            metrics.add("stream_audio_s", self.engine.chunk_ms / 1000)
        if self.pending:
            self.engine._wake.set()

        await self._maybe_finalize(now)

    async def on_step(self, step: _Step, text: str, rtf: Optional[float] = None):
        now = time.time()
        # The RNN-T hypothesis is never reset (as in NeMo's streaming script): it holds the
        # whole call, and the current sentence is whatever comes after the committed words.
        self.words = text.split()
        text = " ".join(self.words[self.committed:])
        self.text = text
        if text and text != self.sent_text:
            self.sent_text = text
            lat = (now - step.t_arrival) * 1000
            metrics.observe("partial_ms", lat)
            first = None
            if self.first_pending and self.t_speech_start is not None:
                self.first_pending = False
                first = max(0.0, (now - self.t_speech_start) * 1000)
                metrics.observe("first_token_ms", first)
            await self.send({"type": "interim", "text": text, "is_final": False,
                             "latency_ms": round(lat, 1), "chunk_ms": self.engine.chunk_ms,
                             "rtf": None if rtf is None else round(rtf, 4),
                             "first_token_ms": None if first is None else round(first, 1)})
        # first update covering the end of speech = the sentence is fully on screen
        if (not self.eos_reported and self.speech_end_pos is not None
                and step.audio_end_s >= self.speech_end_pos):
            self.eos_reported = True
            eos = (now - self.speech_end_t) * 1000
            metrics.observe("eos_ms", eos)
            await self.send({"type": "eos", "eos_ms": round(eos, 1)})
        await self._maybe_finalize(now)

    async def _maybe_finalize(self, now: float):
        """Commit the sentence after enough silence, once its audio has been decoded."""
        if self.speaking or self.speech_end_pos is None or not self.text:
            return
        if (now - self.speech_end_t) * 1000 < self.engine.cfg.endpoint_silence_ms:
            return
        if self.pending or self.busy:
            return
        text, self.text, self.sent_text = self.text, "", ""
        self.committed = len(self.words)
        await self.send({"type": "final", "text": text, "is_final": True,
                         "duration": None, "processing_time": None, "timestamp": now})

    async def finish(self):
        """Client stopped sending: push a little silence through the encoder's look-ahead,
        wait for it to be decoded, and send whatever is left as the last final."""
        await self.feed(np.zeros(int(self.input_rate * 0.6), dtype=np.int16).tobytes())
        for _ in range(250):                              # at most ~5 s
            if not self.pending and not self.busy:
                break
            await asyncio.sleep(0.02)
        if self.text:
            text, self.text, self.sent_text = self.text, "", ""
            self.committed = len(self.words)
            await self.send({"type": "final", "text": text, "is_final": True,
                             "duration": None, "processing_time": None, "timestamp": time.time()})

    async def close(self):
        self.closed = True
        self.engine._remove(self)
