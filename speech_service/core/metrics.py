"""Small in-process metrics: open streams and latency percentiles, shown on /health."""

import threading
from collections import defaultdict, deque
from typing import Dict


class Metrics:
    def __init__(self, window: int = 2000):
        self._lock = threading.Lock()
        self._obs = defaultdict(lambda: deque(maxlen=window))
        self._sums = defaultdict(float)
        self.open_streams = 0
        self.tts_open_streams = 0

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self._obs[name].append(float(value))

    def add(self, name: str, amount: float) -> None:
        with self._lock:
            self._sums[name] += amount

    def stream_opened(self) -> None:
        with self._lock:
            self.open_streams += 1

    def stream_closed(self) -> None:
        with self._lock:
            self.open_streams = max(0, self.open_streams - 1)

    def tts_stream(self, delta: int) -> None:
        with self._lock:
            self.tts_open_streams = max(0, self.tts_open_streams + delta)

    def snapshot(self) -> Dict:
        with self._lock:
            out = {"open_streams": self.open_streams, "tts_open_streams": self.tts_open_streams}
            if self._sums.get("tts_audio_s"):
                out["tts_rtf"] = round(self._sums["tts_compute_s"] / self._sums["tts_audio_s"], 4)
            for k, d in self._obs.items():
                v = sorted(d)
                if v:
                    out[k] = {"p50": round(v[len(v) // 2], 1), "p95": round(v[int(0.95 * (len(v) - 1))], 1),
                              "n": len(v)}
            if self._sums.get("audio_s"):
                out["rtf"] = round(self._sums["compute_s"] / self._sums["audio_s"], 4)
            return out


metrics = Metrics()
