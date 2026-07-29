"""Versioned task, observation, policy, health, reward, and trajectory models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cuaroll.schema.action import Action, CoordinateTransform
from cuaroll.schema.version import SCHEMA_VERSION


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TaskSpec(StrictModel):
    task_id: str
    instruction: str
    source: str = "local"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactRef(StrictModel):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    uri: str
    media_type: str = Field(pattern=r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+$")
    size_bytes: int = Field(ge=0)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    redacted: bool = False

    @model_validator(mode="after")
    def validate_reference(self) -> ArtifactRef:
        if self.uri != f"sha256:{self.sha256}":
            raise ValueError("artifact URI and digest disagree")
        if (self.width is None) != (self.height is None):
            raise ValueError("artifact width and height must be supplied together")
        return self


def _validate_image_artifact(artifact: ArtifactRef, *, field_name: str) -> None:
    if not artifact.media_type.startswith("image/"):
        raise ValueError(f"{field_name} must reference an image artifact")
    if artifact.width is None or artifact.height is None:
        raise ValueError(f"{field_name} image dimensions are required")


class Observation(StrictModel):
    observation_id: str = Field(default_factory=lambda: new_id("obs"))
    captured_at: datetime = Field(default_factory=utc_now)
    screenshot: ArtifactRef
    active_window: str | None = None
    structured_state: dict[str, Any] = Field(default_factory=dict)
    environment_state_hash: str | None = None

    @model_validator(mode="after")
    def validate_screenshot(self) -> Observation:
        _validate_image_artifact(self.screenshot, field_name="observation screenshot")
        return self


class PolicySpec(StrictModel):
    policy_id: str
    model: str
    checkpoint: str | None = Field(default=None, min_length=1)
    backend: str = "openai-compatible"
    backend_version: str | None = Field(default=None, min_length=1)
    tokenizer_id: str | None = Field(default=None, min_length=1)
    tokenizer_revision: str | None = Field(default=None, min_length=1)
    prompt_version: str = "opencua-v1"
    parser_version: str = "opencua-v1"
    sampling: dict[str, Any] = Field(default_factory=dict)


class PolicyImageRole(str, Enum):
    CURRENT = "current"
    HISTORY = "history"
    AUXILIARY = "auxiliary"


class PolicyImageInput(StrictModel):
    artifact: ArtifactRef
    role: PolicyImageRole
    source_observation_id: str | None = None

    @model_validator(mode="after")
    def validate_image_input(self) -> PolicyImageInput:
        _validate_image_artifact(self.artifact, field_name="policy image input")
        if (
            self.role in {PolicyImageRole.CURRENT, PolicyImageRole.HISTORY}
            and self.source_observation_id is None
        ):
            raise ValueError(
                "current and history policy images require a source observation ID"
            )
        return self


class PolicyRequest(StrictModel):
    request_id: str = Field(default_factory=lambda: new_id("req"))
    model: str
    system_prompt: str | None = None
    user_prompt: str
    image_inputs: list[PolicyImageInput] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=1024, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(StrictModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class SampledToken(StrictModel):
    token_id: int = Field(ge=0)
    logprob: float = Field(le=0)
    text: str | None = None


class PolicyGenerationProvenance(StrictModel):
    """Native sampler evidence bound to an exact policy request and response."""

    source: Literal["native_sampler"] = "native_sampler"
    policy_checkpoint: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    backend_version: str = Field(min_length=1)
    tokenizer_id: str = Field(min_length=1)
    tokenizer_revision: str = Field(min_length=1)
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampled_tokens: list[SampledToken] = Field(min_length=1)


class PolicyResponse(StrictModel):
    request_id: str
    response_id: str | None = None
    raw_text: str
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    generation_provenance: PolicyGenerationProvenance | None = None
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

    @model_validator(mode="after")
    def validate_health_evidence(self) -> HealthReport:
        if self.status == HealthStatus.HEALTHY and any(
            not item.ok for item in self.evidence
        ):
            raise ValueError("healthy report contains failing evidence")
        return self

    @property
    def is_healthy(self) -> bool:
        return self.status == HealthStatus.HEALTHY and all(
            item.ok for item in self.evidence
        )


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

    @model_validator(mode="after")
    def validate_execution_state(self) -> ExecutionResult:
        if not self.accepted and self.failure is None:
            raise ValueError("rejected execution requires failure evidence")
        if self.accepted and self.failure is not None:
            raise ValueError("accepted execution cannot contain failure evidence")
        if self.accepted and not self.dry_run and not self.executed_events:
            raise ValueError("live accepted execution requires executed event evidence")
        return self


class RewardOutcome(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"
    UNKNOWN = "unknown"


class RewardResult(StrictModel):
    execution_valid: bool
    score: float | None = None
    outcome: RewardOutcome
    success_threshold: float | None = None
    components: dict[str, float | bool | str] = Field(default_factory=dict)
    verifier_id: str
    verifier_version: str
    evidence_refs: list[str] = Field(default_factory=list)
    failure: FailureEvidence | None = None

    @model_validator(mode="after")
    def validate_reward_state(self) -> RewardResult:
        if not self.execution_valid:
            if self.failure is None:
                raise ValueError("invalid verifier execution requires failure evidence")
            if self.outcome != RewardOutcome.UNKNOWN or self.score is not None:
                raise ValueError("invalid verifier execution cannot assert an outcome or score")
        elif self.failure is not None:
            raise ValueError("valid verifier execution cannot contain failure evidence")
        if self.success_threshold is not None:
            if self.score is None:
                raise ValueError("a success threshold requires a numeric score")
            threshold_says_success = self.score >= self.success_threshold
            outcome_says_success = self.outcome == RewardOutcome.SUCCESS
            if threshold_says_success != outcome_says_success:
                raise ValueError("score, success threshold, and outcome are inconsistent")
        return self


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
    policy_request: PolicyRequest | None = None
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
    ANALYSIS = "analysis"
    SFT = "sft"
    PREFERENCE = "preference"
    OFFLINE_RL = "offline_rl"
    ONLINE_RL = "online_rl"


class PurposeAdmission(StrictModel):
    purpose: TrainingPurpose
    admitted: bool
    reasons: list[str] = Field(default_factory=list)


class TrainabilityDecision(StrictModel):
    admissions: list[PurposeAdmission]
    policy_failure: bool = False
    system_failure: bool = False
    verifier_valid: bool = False

    @model_validator(mode="after")
    def validate_unique_purposes(self) -> TrainabilityDecision:
        purposes = [admission.purpose for admission in self.admissions]
        if len(purposes) != len(set(purposes)):
            raise ValueError("each trajectory purpose must have exactly one admission")
        if set(purposes) != set(TrainingPurpose):
            raise ValueError("admissions must cover every trajectory purpose")
        return self

    def for_purpose(self, purpose: TrainingPurpose) -> PurposeAdmission:
        return next(item for item in self.admissions if item.purpose == purpose)

    @property
    def trainable(self) -> bool:
        return any(
            item.admitted and item.purpose != TrainingPurpose.ANALYSIS
            for item in self.admissions
        )

    @property
    def purposes(self) -> set[TrainingPurpose]:
        return {
            item.purpose
            for item in self.admissions
            if item.admitted and item.purpose != TrainingPurpose.ANALYSIS
        }

    @property
    def reasons(self) -> list[str]:
        return sorted(
            {
                reason
                for item in self.admissions
                if item.purpose != TrainingPurpose.ANALYSIS
                for reason in item.reasons
            }
        )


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


class ArtifactIntegrityReport(StrictModel):
    verified: bool
    checked_artifacts: int = Field(ge=0)
    missing: list[str] = Field(default_factory=list)
    mismatched: list[str] = Field(default_factory=list)


class HealthSummary(StrictModel):
    reports_checked: int = Field(ge=0)
    all_required_checks_healthy: bool
    preflight_status: HealthStatus | None = None
    final_status: HealthStatus | None = None
    non_healthy_statuses: list[HealthStatus] = Field(default_factory=list)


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
    incidents: list[FailureEvidence] = Field(default_factory=list)
    preflight_health: HealthReport | None = None
    final_health: HealthReport | None = None
    health_summary: HealthSummary | None = None
    trainability: TrainabilityDecision | None = None
    artifact_manifest: ArtifactManifest = Field(default_factory=ArtifactManifest)
    artifact_integrity: ArtifactIntegrityReport | None = None
    git_commit: str | None = None
    config_hash: str | None = None

    @model_validator(mode="after")
    def validate_termination_step_reference(self) -> CUATrajectory:
        if self.termination is None or self.termination.step_id is None:
            return self
        step_ids = {step.step_id for step in self.steps}
        if self.termination.step_id not in step_ids:
            raise ValueError("termination step_id must reference an existing step")
        return self
