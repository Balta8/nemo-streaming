"""Data types every TTS provider uses, whatever engine is behind it."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class VoiceInfo(BaseModel):
    """A voice a model can speak with."""
    id: str
    title: str
    description: str = ""
    kind: Literal["trained", "preset", "profile"] = Field("preset", description=(
        "trained: the model was fine-tuned on this voice; preset: a voice that shipped with the model; "
        "profile: a voice made from a reference recording"))
    default: bool = False


class TTSCapabilities(BaseModel):
    """What a TTS provider can do. The API and the UI read this instead of guessing."""
    streaming: bool = True
    sample_rate: int = Field(44100, description="Hz of the PCM16 mono audio it returns")
    languages: List[str] = ["ar"]
    emotions: List[str] = Field([], description="Emotion tags it understands, e.g. happy -> <happy>")
    events: List[str] = Field([], description="Inline event tags it understands, e.g. laugh -> <laugh>")
    default_steps: int = 8


class TTSProviderInfo(BaseModel):
    id: str
    type: str
    model: str
    title: str
    description: str = ""
    default: bool = False
    loaded: bool = False
    capabilities: TTSCapabilities
    voices: List[VoiceInfo] = []
    details: dict = {}


class SpeechRequest(BaseModel):
    """One thing to say. Ranges are checked by the API (so errors keep the common error shape)."""
    text: str = Field(..., description="Arabic text without diacritics; tags inline, e.g. 'أهلا <laugh> وسهلا'")
    provider: Optional[str] = Field(None, description="TTS model id; empty = default")
    voice: Optional[str] = Field(None, description="voice id of that model; empty = its default voice")
    emotion: Optional[str] = Field(None, description="happy | sad | calm | angry; prepended to every chunk")
    speed: float = Field(1.0, description="1.0 = natural pace")
    steps: Optional[int] = Field(None, description="flow-matching steps (quality vs. speed); empty = model default")
    first_chunk_words: int = Field(3, description="words in the first streamed chunk (0 = whole first sentence)")
    seed: Optional[int] = Field(None, description="fixed seed for repeatable output")


class ChunkStats(BaseModel):
    """Timings for one generated chunk. All times are measured on the server."""
    index: int
    text: str
    words: int
    queue_ms: float = Field(..., description="waited for the GPU worker")
    gen_ms: float = Field(..., description="text encoder + duration + flow matching")
    vocoder_ms: float
    audio_s: float
    rtf: float = Field(..., description="(gen_ms + vocoder_ms) / audio length")
    ready_ms: float = Field(..., description="since the request arrived")


class SpeechStats(BaseModel):
    chunks: int
    audio_s: float
    first_chunk_ms: float = Field(..., description="request arrival -> first audio ready on the server")
    total_ms: float
    rtf: float
