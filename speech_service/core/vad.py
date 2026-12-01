import logging
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Silero VAD operates on FIXED-SIZE frames: exactly 512 samples @ 16kHz.
# Feeding it anything else raises / degrades — incoming audio of arbitrary
# length must be re-chunked into these frames (see StatefulVAD).
VAD_FRAME_SAMPLES = 512
VAD_SAMPLE_RATE = 16000


class VADEngine:
    """
    Wrapper for the shared Silero VAD model.
    The model is shared across sessions; each session gets its own
    stateful iterator via create_session().
    """

    def __init__(self):
        logger.info("⏳ Loading Silero VAD model...")
        self.model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
            trust_repo=True,  # avoid interactive trust prompt (breaks headless runs)
        )
        self.VADIterator = utils[3]
        logger.info("✅ Silero VAD loaded successfully.")

    def create_session(self):
        """Returns a stateful VAD iterator for a specific user session."""
        return self.VADIterator(self.model)


# Lazily-created singleton — deliberately NOT instantiated at import time:
# torch.hub.load may hit the network, so loading belongs in app startup
# (lifespan), not in whatever first imports this module.
_engine: Optional[VADEngine] = None


def get_vad_engine() -> VADEngine:
    global _engine
    if _engine is None:
        _engine = VADEngine()
    return _engine


class StatefulVAD:
    """
    Per-session VAD state.

    Accepts audio chunks of ANY length (16kHz float32), internally
    re-chunks them into the 512-sample frames Silero requires, and
    tracks the speaking/silent state across frames. Leftover samples
    (< 512) are carried over to the next call.
    """

    def __init__(self):
        self.iterator = get_vad_engine().create_session()
        self.is_speaking = False
        self._residual = np.empty(0, dtype=np.float32)

    def process_chunk(self, audio_16k: np.ndarray) -> bool:
        """
        Feed a chunk of audio (16kHz, float32, any length) to the VAD.
        Returns True if the current state is SPEAKING, False if SILENT.
        """
        audio = np.concatenate((self._residual, audio_16k))

        n_frames = len(audio) // VAD_FRAME_SAMPLES
        for i in range(n_frames):
            frame = audio[i * VAD_FRAME_SAMPLES:(i + 1) * VAD_FRAME_SAMPLES]
            # iterator(frame) returns a dict when a boundary is crossed
            # ({'start': ...} or {'end': ...}), or None otherwise.
            speech_dict = self.iterator(torch.from_numpy(frame), return_seconds=False)
            if speech_dict:
                if "start" in speech_dict:
                    self.is_speaking = True
                elif "end" in speech_dict:
                    self.is_speaking = False

        self._residual = audio[n_frames * VAD_FRAME_SAMPLES:]
        return self.is_speaking

    def reset(self):
        self.iterator.reset_states()
        self.is_speaking = False
        self._residual = np.empty(0, dtype=np.float32)
