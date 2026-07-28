"""Versioned task, observation, policy, health, reward, and trajectory models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from cuaroll.schema.action import Action, CoordinateTransform
from cuaroll.schema.version import SCHEMA_VERSION


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskSpec(StrictModel):
    task_id: str
    instruction: str
    source: str = "local"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactRef(StrictModel):
    sha256: str
    uri: str
    media_type: str
    size_bytes: int = Field(ge=0)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    redacted: bool = False


class Observation(StrictModel):
    observation_id: str = Field(default_factory=lambda: new_id("obs"))
    captured_at: datetime = Field(default_factory=utc_now)
    screenshot: ArtifactRef
    active_window: str | None = None
    structured_state: dict[str, Any] = Field(default_factory=dict)
    environment_state_hash: str | None = None


class PolicySpec(StrictModel):
    policy_id: str
    model: str
    checkpoint: str | None = None
    backend: str = "openai-compatible"
    prompt_version: str = "opencua-v1"
    parser_version: str = "opencua-v1"
    sampling: dict[str, Any] = Field(default_factory=dict)


class PolicyRequest(StrictModel):
    request_id: str = Field(default_factory=lambda: new_id("req"))
    model: str
    system_prompt: str | None = None
    user_prompt: str
    image_refs: list[ArtifactRef] = Field(default_factory=list)
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=1024, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(StrictModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class PolicyResponse(StrictModel):
    request_id: str
    response_id: str | None = None
    raw_text: str
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0)
    provider_metadata: dict[str, Any] = Field(default_factory=dict)


class HealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class HealthEvidence(StrictModel):
    probe: str
    ok: bool
    message: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class HealthReport(StrictModel):
    status: HealthStatus
    checked_at: datetime = Field(default_factory=utc_now)
    evidence: list[HealthEvidence] = Field(default_factory=list)

    @property
    def is_healthy(self) -> bool:
        return self.status == HealthStatus.HEALTHY


class FailureDomain(str, Enum):
    POLICY = "policy"
    ENVIRONMENT = "environment"
    EXECUTOR = "executor"
    MODEL_SERVICE = "model_service"
    PARSER = "parser"
    VERIFIER = "verifier"
    RUNTIME = "runtime"


class FailureEvidence(StrictModel):
    domain: FailureDomain
    code: str
    message: str
    retriable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class ExecutionResult(StrictModel):
    accepted: bool
    dry_run: bool = True
    executed_events: list[dict[str, Any]] = Field(default_factory=list)
    coordinate_transforms: list[CoordinateTransform] = Field(default_factory=list)
    latency_ms: float = Field(default=0, ge=0)
    failure: FailureEvidence | None = None


class RewardResult(StrictModel):
    execution_valid: bool
    score: float | None = None
    components: dict[str, float | bool | str] = Field(default_factory=dict)
    verifier_id: str
    verifier_version: str
    evidence_refs: list[str] = Field(default_factory=list)
    failure: FailureEvidence | None = None


class StepTiming(StrictModel):
    capture_ms: float = Field(default=0, ge=0)
    preprocess_ms: float = Field(default=0, ge=0)
    queue_ms: float = Field(default=0, ge=0)
    model_ms: float = Field(default=0, ge=0)
    parse_ms: float = Field(default=0, ge=0)
    execute_ms: float = Field(default=0, ge=0)
    stabilize_ms: float = Field(default=0, ge=0)

    @property
    def total_ms(self) -> float:
        return sum(
            (
                self.capture_ms,
                self.preprocess_ms,
                self.queue_ms,
                self.model_ms,
                self.parse_ms,
                self.execute_ms,
                self.stabilize_ms,
            )
        )


class StepTrace(StrictModel):
    step_id: int = Field(ge=0)
    observation: Observation
    policy_request: PolicyRequest
    policy_response: PolicyResponse | None = None
    parsed_action: Action | None = None
    execution: ExecutionResult | None = None
    health_before: HealthReport
    health_after: HealthReport | None = None
    timing: StepTiming = Field(default_factory=StepTiming)
    failure: FailureEvidence | None = None


class TerminationKind(str, Enum):
    SUCCESS = "success"
    COMPLETED = "completed"
    POLICY_FAILURE = "policy_failure"
    SYSTEM_FAILURE = "system_failure"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"


class Termination(StrictModel):
    kind: TerminationKind
    reason: str
    step_id: int | None = Field(default=None, ge=0)
    failure: FailureEvidence | None = None


class TrainingPurpose(str, Enum):
    SFT = "sft"
    PREFERENCE = "preference"
    OFFLINE_RL = "offline_rl"
    ONLINE_RL = "online_rl"


class TrainabilityDecision(StrictModel):
    trainable: bool
    purposes: set[TrainingPurpose] = Field(default_factory=set)
    reasons: list[str] = Field(default_factory=list)
    policy_failure: bool = False
    system_failure: bool = False
    verifier_valid: bool = False


class EnvironmentSpec(StrictModel):
    environment_id: str
    adapter: str
    platform: str
    version: str | None = None
    snapshot: str | None = None
    configuration_hash: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactManifest(StrictModel):
    artifacts: list[ArtifactRef] = Field(default_factory=list)


class CUATrajectory(StrictModel):
    schema_version: Literal["0.1.0"] = SCHEMA_VERSION
    trajectory_id: str = Field(default_factory=lambda: new_id("traj"))
    created_at: datetime = Field(default_factory=utc_now)
    finalized_at: datetime | None = None
    task: TaskSpec
    environment: EnvironmentSpec
    policy: PolicySpec
    steps: list[StepTrace] = Field(default_factory=list)
    reward: RewardResult | None = None
    termination: Termination | None = None
    system_health: HealthReport | None = None
    trainability: TrainabilityDecision | None = None
    artifact_manifest: ArtifactManifest = Field(default_factory=ArtifactManifest)
    git_commit: str | None = None
    config_hash: str | None = None
