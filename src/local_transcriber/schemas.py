from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class Source:
    time: str
    text: str
    visual: bool = False


class Action(BaseModel):
    action: Literal["list", "ask", "segments", "edit", "rename", "export", "cancel", "delete"]
    recording: str = Field(default="", max_length=64)
    target: str = Field(default="", max_length=64)
    text: str = Field(default="", max_length=3000)
