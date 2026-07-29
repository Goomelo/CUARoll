"""Typed computer-use actions and coordinate provenance."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_ACTION_DURATION_S = 60.0
MAX_SCROLL_DELTA = 100_000.0
MAX_TEXT_INTERVAL_S = 10.0
MAX_WAIT_SECONDS = 60.0


class StrictModel(BaseModel):
    """Base model that rejects unknown fields and non-finite numbers."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CoordinateSpace(str, Enum):
    NORMALIZED = "normalized"
    MODEL_PIXELS = "model_pixels"
    LOGICAL_PIXELS = "logical_pixels"
    PHYSICAL_PIXELS = "physical_pixels"


class Point(StrictModel):
    x: float
    y: float
    space: CoordinateSpace = CoordinateSpace.MODEL_PIXELS


class CoordinateTransform(StrictModel):
    source: CoordinateSpace
    target: CoordinateSpace
    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    source_width: int | None = Field(default=None, ge=1)
    source_height: int | None = Field(default=None, ge=1)
    target_width: int | None = Field(default=None, ge=1)
    target_height: int | None = Field(default=None, ge=1)
    dpi_scale: float | None = Field(default=None, gt=0)


class Click(StrictModel):
    type: Literal["click"] = "click"
    point: Point
    button: Literal["left", "middle", "right"] = "left"


class DoubleClick(StrictModel):
    type: Literal["double_click"] = "double_click"
    point: Point
    button: Literal["left", "middle", "right"] = "left"


class Move(StrictModel):
    type: Literal["move"] = "move"
    point: Point
    duration_s: float | None = Field(default=None, ge=0, le=MAX_ACTION_DURATION_S)


class Drag(StrictModel):
    type: Literal["drag"] = "drag"
    end: Point
    start: Point | None = None
    duration_s: float | None = Field(default=None, ge=0, le=MAX_ACTION_DURATION_S)
    button: Literal["left", "middle", "right"] = "left"


class Scroll(StrictModel):
    type: Literal["scroll"] = "scroll"
    delta: float = Field(ge=-MAX_SCROLL_DELTA, le=MAX_SCROLL_DELTA)
    point: Point | None = None


class TypeText(StrictModel):
    type: Literal["type_text"] = "type_text"
    text: str
    interval_s: float | None = Field(default=None, ge=0, le=MAX_TEXT_INTERVAL_S)


class KeyPress(StrictModel):
    type: Literal["key_press"] = "key_press"
    key: str
    presses: int = Field(default=1, ge=1)


class Hotkey(StrictModel):
    type: Literal["hotkey"] = "hotkey"
    keys: list[str] = Field(min_length=2)


class Wait(StrictModel):
    type: Literal["wait"] = "wait"
    seconds: float = Field(ge=0, le=MAX_WAIT_SECONDS)


class Finish(StrictModel):
    type: Literal["finish"] = "finish"
    reason: str | None = None


Action = Annotated[
    Click | DoubleClick | Move | Drag | Scroll | TypeText | KeyPress | Hotkey | Wait | Finish,
    Field(discriminator="type"),
]
