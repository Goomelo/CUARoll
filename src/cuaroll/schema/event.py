"""Append-only trajectory event envelope."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cuaroll.schema.trajectory import new_id, utc_now
from cuaroll.schema.version import SCHEMA_VERSION


class EventKind(str, Enum):
    EPISODE_STARTED = "episode_started"
    ENVIRONMENT_ACQUIRED = "environment_acquired"
    ENVIRONMENT_RESET = "environment_reset"
    HEALTH_CHECKED = "health_checked"
    OBSERVATION_CAPTURED = "observation_captured"
    POLICY_REQUESTED = "policy_requested"
    POLICY_RESPONDED = "policy_responded"
    ACTION_PARSED = "action_parsed"
    ACTION_EXECUTED = "action_executed"
    VERIFIER_RAN = "verifier_ran"
    EPISODE_TERMINATED = "episode_terminated"
    TRAINABILITY_DECIDED = "trainability_decided"
    TRAJECTORY_FINALIZED = "trajectory_finalized"
    ERROR = "error"


class EventEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    event_id: str = Field(default_factory=lambda: new_id("evt"))
    sequence: int = Field(ge=0)
    trajectory_id: str
    kind: EventKind
    recorded_at: datetime = Field(default_factory=utc_now)
    payload: dict[str, Any] = Field(default_factory=dict)
