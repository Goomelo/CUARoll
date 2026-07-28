"""Deterministic trajectory admission rules."""

from __future__ import annotations

from cuaroll.schema import (
    CUATrajectory,
    HealthStatus,
    TerminationKind,
    TrainabilityDecision,
    TrainingPurpose,
)


def decide_trainability(trajectory: CUATrajectory) -> TrainabilityDecision:
    """Classify whether a finalized trajectory can be used for learning.

    The gate is deliberately conservative. A system or verifier failure never
    becomes a negative policy example.
    """

    termination = trajectory.termination
    reward = trajectory.reward
    reasons: list[str] = []

    if termination is None:
        return TrainabilityDecision(
            trainable=False,
            reasons=["trajectory_not_terminated"],
            verifier_valid=False,
        )

    system_failure = termination.kind == TerminationKind.SYSTEM_FAILURE
    if trajectory.system_health is not None and (
        trajectory.system_health.status == HealthStatus.UNHEALTHY
    ):
        system_failure = True
        reasons.append("environment_unhealthy")

    if system_failure:
        reasons.append("system_failure")
        return TrainabilityDecision(
            trainable=False,
            reasons=sorted(set(reasons)),
            system_failure=True,
            verifier_valid=bool(reward and reward.execution_valid),
        )

    if reward is None:
        return TrainabilityDecision(
            trainable=False,
            reasons=["reward_missing"],
            policy_failure=termination.kind == TerminationKind.POLICY_FAILURE,
            verifier_valid=False,
        )

    if not reward.execution_valid:
        return TrainabilityDecision(
            trainable=False,
            reasons=["verifier_execution_invalid"],
            system_failure=True,
            verifier_valid=False,
        )

    if reward.score is None:
        return TrainabilityDecision(
            trainable=False,
            reasons=["reward_has_no_training_score"],
            policy_failure=termination.kind == TerminationKind.POLICY_FAILURE,
            verifier_valid=True,
        )

    common = {
        TrainingPurpose.PREFERENCE,
        TrainingPurpose.OFFLINE_RL,
        TrainingPurpose.ONLINE_RL,
    }
    policy_failure = termination.kind == TerminationKind.POLICY_FAILURE or reward.score <= 0

    if not policy_failure and reward.score > 0:
        return TrainabilityDecision(
            trainable=True,
            purposes=common | {TrainingPurpose.SFT},
            reasons=["valid_positive_outcome"],
            verifier_valid=True,
        )

    return TrainabilityDecision(
        trainable=True,
        purposes=common,
        reasons=["valid_policy_failure_or_zero_reward"],
        policy_failure=True,
        verifier_valid=True,
    )
