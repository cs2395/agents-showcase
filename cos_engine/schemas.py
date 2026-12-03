"""Validated structured outputs for the CoS engine."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


MessageSource = Annotated[str, Field(pattern=r"^msg#\d+$")]


class AskAnswer(BaseModel):
    question: str
    answer: str
    sources: list[MessageSource]


class OpenLoopItem(BaseModel):
    """Fields consumed by the open-loops graph and scoring adapter."""

    model_config = ConfigDict(extra="allow")

    bucket: str
    who: str = ""
    what: str
    quote: str = ""
    source_msg: int = Field(ge=1)
