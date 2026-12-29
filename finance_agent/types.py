"""Shared constrained types based on typing.Annotated and Pydantic Field."""

from typing import Annotated, Literal

from pydantic import Field

DocId = Annotated[
    str,
    Field(min_length=1, max_length=64, pattern=r"^[A-Z0-9_]+$"),
]
PageNumber = Annotated[int, Field(ge=1, le=500)]
ThreadId = Annotated[str, Field(min_length=1, max_length=128)]
UserId = Annotated[str, Field(min_length=1, max_length=128)]
NonEmptyStr = Annotated[str, Field(min_length=1)]
SearchQuery = Annotated[str, Field(min_length=1, max_length=2000)]
TopK = Annotated[int, Field(ge=1, le=50)]
ScoreValue = Annotated[float, Field(ge=0.0)]
ChunkType = Literal["text", "table"]
RequestStatus = Literal["ok", "error", "insufficient_info"]
EvalScore = Literal[0.0, 0.5, 1.0]
