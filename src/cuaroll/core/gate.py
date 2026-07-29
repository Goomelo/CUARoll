"""Evidence-based, purpose-specific trajectory admission rules."""

from __future__ import annotations

from cuaroll.core.action_validation import action_coordinate_errors
from cuaroll.core.provenance import (
    policy_generation_provenance_errors,
    policy_input_provenance_errors,
)
from cuaroll.schema import (
    CUATrajectory,
    FailureDomain,
    HealthStatus,
    PurposeAdmission,
    RewardOutcome,
    TerminationKind,
    TrainabilityDecision,
    TrainingPurpose,
)


def _append(reasons: list[str], condition: bool, reason: str) -> None:
    if condition:
        reasons.append(reason)


def _evidence_reasons(trajectory: CUATrajectory) -> list[str]:
    """Validate evidence shared by every model-training purpose."""

    reasons: list[str] = []
    termination = trajectory.termination
    reward = trajectory.reward

    _append(reasons, termination is None, "trajectory_not_terminated")
    _append(reasons, not trajectory.steps, "no_interaction_steps")
    _append(
        reasons,
        trajectory.preflight_health is None,
        "preflight_health_missing",
    )
    _append(reasons, trajectory.final_health is None, "final_health_missing")
    _append(reasons, trajectory.health_summary is None, "health_summary_missing")
    _append(
        reasons,
        trajectory.preflight_health is not None
        and trajectory.preflight_health.status != HealthStatus.HEALTHY,
        "preflight_health_not_healthy",
    )
    _append(
        reasons,
        trajectory.final_health is not None
        and trajectory.final_health.status != HealthStatus.HEALTHY,
        "final_health_not_healthy",
    )
    _append(
        reasons,
        trajectory.health_summary is not None
        and not trajectory.health_summary.all_required_checks_healthy,
        "health_evidence_incomplete_or_unhealthy",
    )
    expected_health_reports = 2 + (2 * len(trajectory.steps))
    _append(
        reasons,
        trajectory.health_summary is not None
        and trajectory.health_summary.reports_checked != expected_health_reports,
        "health_report_count_inconsistent",
    )

    _append(
        reasons,
        trajectory.artifact_integrity is None,
        "artifact_integrity_not_checked",
    )
    _append(
        reasons,
        trajectory.artifact_integrity is not None
        and not trajectory.artifact_integrity.verified,
        "artifact_integrity_failed",
    )
    _append(
        reasons,
        trajectory.artifact_integrity is not None
        and trajectory.artifact_integrity.checked_artifacts
        != len(trajectory.artifact_manifest.artifacts),
        "artifact_integrity_count_inconsistent",
    )

    system_incidents = [
        incident
        for incident in trajectory.incidents
        if incident.domain != FailureDomain.POLICY
    ]
    _append(reasons, bool(system_incidents), "system_incident_recorded")
    _append(
        reasons,
        termination is not None
        and termination.kind == TerminationKind.SYSTEM_FAILURE,
        "system_failure",
    )
    step_ids = {step.step_id for step in trajectory.steps}
    _append(
        reasons,
        termination is not None
        and termination.step_id is not None
        and termination.step_id not in step_ids,
        "termination_step_reference_invalid",
    )

    manifest_digests = {
        artifact.sha256 for artifact in trajectory.artifact_manifest.artifacts
    }
    for expected_step_id, step in enumerate(trajectory.steps):
        prefix = f"step_{expected_step_id}"
        _append(
            reasons,
            step.step_id != expected_step_id,
            f"{prefix}_sequence_invalid",
        )
        _append(
            reasons,
            step.observation.screenshot.sha256 not in manifest_digests,
            f"{prefix}_observation_artifact_untracked",
        )
        _append(
            reasons,
            step.policy_request is None,
            f"{prefix}_policy_request_missing",
        )
        if step.policy_request is not None:
            _append(
                reasons,
                step.policy_request.model != trajectory.policy.model,
                f"{prefix}_policy_model_mismatch",
            )
            provenance_errors = policy_input_provenance_errors(
                step.policy_request,
                current_observation=step.observation,
                available_observations=[
                    available_step.observation
                    for available_step in trajectory.steps[: expected_step_id + 1]
                ],
                artifact_manifest=trajectory.artifact_manifest,
            )
            reasons.extend(
                f"{prefix}_{provenance_error}"
                for provenance_error in provenance_errors
            )
        _append(
            reasons,
            step.policy_response is None,
            f"{prefix}_policy_response_missing",
        )
        _append(
            reasons,
            step.policy_response is not None
            and step.policy_request is not None
            and step.policy_response.request_id != step.policy_request.request_id,
            f"{prefix}_request_response_mismatch",
        )
        if (
            step.policy_request is not None
            and step.policy_response is not None
            and step.policy_response.generation_provenance is not None
        ):
            generation_errors = policy_generation_provenance_errors(
                policy=trajectory.policy,
                request=step.policy_request,
                response=step.policy_response,
            )
            reasons.extend(
                f"{prefix}_{generation_error}"
                for generation_error in generation_errors
            )
        _append(
            reasons,
            step.parsed_action is None,
            f"{prefix}_parsed_action_missing",
        )
        if step.parsed_action is not None:
            coordinate_errors = action_coordinate_errors(
                step.parsed_action,
                step.observation,
            )
            reasons.extend(
                f"{prefix}_{coordinate_error}"
                for coordinate_error in coordinate_errors
            )
        _append(reasons, step.execution is None, f"{prefix}_execution_missing")
        _append(
            reasons,
            step.execution is not None and not step.execution.accepted,
            f"{prefix}_execution_rejected",
        )
        _append(
            reasons,
            step.execution is not None and step.execution.dry_run,
            f"{prefix}_execution_is_dry_run",
        )
        _append(
            reasons,
            step.execution is not None and step.execution.failure is not None,
            f"{prefix}_execution_failed",
        )
        _append(
            reasons,
            step.health_before.status != HealthStatus.HEALTHY,
            f"{prefix}_health_before_not_healthy",
        )
        _append(
            reasons,
            step.health_after is None,
            f"{prefix}_health_after_missing",
        )
        _append(
            reasons,
            step.health_after is not None
            and step.health_after.status != HealthStatus.HEALTHY,
            f"{prefix}_health_after_not_healthy",
        )

    _append(reasons, reward is None, "reward_missing")
    _append(
        reasons,
        reward is not None and not reward.execution_valid,
        "verifier_execution_invalid",
    )
    if termination is not None and reward is not None and reward.execution_valid:
        _append(
            reasons,
            termination.kind == TerminationKind.SUCCESS
            and reward.outcome != RewardOutcome.SUCCESS,
            "success_termination_without_success_outcome",
        )
        _append(
            reasons,
            termination.kind != TerminationKind.SUCCESS
            and reward.outcome == RewardOutcome.SUCCESS,
            "success_outcome_without_success_termination",
        )

    return sorted(set(reasons))


def _admission(
    purpose: TrainingPurpose,
    common_reasons: list[str],
    extra_reasons: list[str] | None = None,
) -> PurposeAdmission:
    reasons = sorted(set(common_reasons + (extra_reasons or [])))
    return PurposeAdmission(purpose=purpose, admitted=not reasons, reasons=reasons)


def _rl_provenance_reasons(
    trajectory: CUATrajectory,
    *,
    purpose: TrainingPurpose,
) -> list[str]:
    reasons: list[str] = []
    for expected_step_id, step in enumerate(trajectory.steps):
        if step.policy_request is None or step.policy_response is None:
            continue
        provenance_errors = policy_generation_provenance_errors(
            policy=trajectory.policy,
            request=step.policy_request,
            response=step.policy_response,
        )
        reasons.extend(
            f"{purpose.value}_step_{expected_step_id}_{error}"
            for error in provenance_errors
        )
    return reasons


def decide_trainability(trajectory: CUATrajectory) -> TrainabilityDecision:
    """Evaluate each use independently from concrete trajectory evidence."""

    common = _evidence_reasons(trajectory)
    reward = trajectory.reward
    termination = trajectory.termination

    sft_reasons: list[str] = []
    _append(
        sft_reasons,
        termination is None or termination.kind != TerminationKind.SUCCESS,
        "sft_requires_success_termination",
    )
    _append(
        sft_reasons,
        reward is None or reward.outcome != RewardOutcome.SUCCESS,
        "sft_requires_explicit_success_outcome",
    )

    comparable_reasons: list[str] = []
    _append(
        comparable_reasons,
        reward is None or reward.score is None,
        "comparable_score_missing",
    )
    _append(
        comparable_reasons,
        reward is None or reward.outcome == RewardOutcome.UNKNOWN,
        "explicit_reward_outcome_missing",
    )

    offline_reasons = comparable_reasons + _rl_provenance_reasons(
        trajectory,
        purpose=TrainingPurpose.OFFLINE_RL,
    )
    online_reasons = comparable_reasons + _rl_provenance_reasons(
        trajectory,
        purpose=TrainingPurpose.ONLINE_RL,
    )

    admissions = [
        PurposeAdmission(
            purpose=TrainingPurpose.ANALYSIS,
            admitted=True,
            reasons=[],
        ),
        _admission(TrainingPurpose.SFT, common, sft_reasons),
        _admission(TrainingPurpose.PREFERENCE, common, comparable_reasons),
        _admission(TrainingPurpose.OFFLINE_RL, common, offline_reasons),
        _admission(TrainingPurpose.ONLINE_RL, common, online_reasons),
    ]

    system_failure = bool(
        termination is not None
        and termination.kind == TerminationKind.SYSTEM_FAILURE
    ) or any(
        incident.domain != FailureDomain.POLICY for incident in trajectory.incidents
    )
    return TrainabilityDecision(
        admissions=admissions,
        policy_failure=bool(
            termination is not None
            and termination.kind == TerminationKind.POLICY_FAILURE
        ),
        system_failure=system_failure,
        verifier_valid=bool(reward and reward.execution_valid),
    )
