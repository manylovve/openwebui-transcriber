from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class Source:
    time: str
    text: str
    visual: bool = False


class TranscriptSegment(BaseModel):
    id: str
    start: float
    end: float
    speaker: int | None
    speakers: list[int]
    overlap: bool
    text: str | None = None
    error: bool = False


class Observation(BaseModel):
    id: str
    time: str
    text: str


class TranscriptionResult(BaseModel):
    markdown: str
    duration: float
    has_audio: bool
    segments: list[TranscriptSegment]
    observations: list[Observation]
    warnings: list[str]
    speaker_names: dict[str, str]


class Action(BaseModel):
    action: Literal["list", "ask", "segments", "edit", "rename", "export", "cancel", "delete"]
    recording: str = Field(default="", max_length=64)
    target: str = Field(default="", max_length=64)
    text: str = Field(default="", max_length=3000)
