"""Data types every STT provider returns, whatever engine is behind it."""

from typing import List, Optional

from pydantic import BaseModel, Field


class Segment(BaseModel):
    """One stretch of speech in a file, with its place in the audio."""
    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    text: str


class Transcript(BaseModel):
    """Result of transcribing a whole file."""
    text: str
    segments: List[Segment] = []
    language: str = "ar"
    duration_s: float = Field(0.0, description="Audio length in seconds")
    processing_s: float = Field(0.0, description="Time spent transcribing")
    provider: str
    model: str
    filename: Optional[str] = None

    @property
    def rtf(self) -> float:
        return self.processing_s / self.duration_s if self.duration_s else 0.0


class Capabilities(BaseModel):
    """What a provider can do. The API and the UI read this instead of guessing."""
    file: bool = True
    streaming: bool = True
    native_streaming: bool = Field(False, description="True: the model streams itself. "
                                   "False: streaming is simulated by cutting speech with VAD")
    timestamps: bool = Field(True, description="Segment start/end times in file results")
    languages: List[str] = ["ar"]
    max_chunk_s: float = Field(20.0, description="Longest piece of audio sent to the model at once")


class ProviderInfo(BaseModel):
    id: str
    type: str
    model: str
    title: str
    description: str = ""
    default: bool = False
    loaded: bool = False
    capabilities: Capabilities
    details: dict = {}
