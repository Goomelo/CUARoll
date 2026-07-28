import unittest

from cuaroll.core import decide_trainability
from cuaroll.schema import (
    CUATrajectory,
    EnvironmentSpec,
    FailureDomain,
    FailureEvidence,
    HealthReport,
    HealthStatus,
    PolicySpec,
    RewardResult,
    TaskSpec,
    Termination,
    TerminationKind,
    TrainingPurpose,
)


def trajectory() -> CUATrajectory:
    return CUATrajectory(
        task=TaskSpec(task_id="task", instruction="test"),
        environment=EnvironmentSpec(
            environment_id="env",
            adapter="test",
            platform="test",
        ),
        policy=PolicySpec(policy_id="policy", model="model"),
    )


class GateTests(unittest.TestCase):
    def test_positive_verified_trajectory_is_sft_eligible(self) -> None:
        item = trajectory()
        item.termination = Termination(kind=TerminationKind.SUCCESS, reason="done")
        item.reward = RewardResult(
            execution_valid=True,
            score=1,
            verifier_id="test",
            verifier_version="1",
        )
        item.system_health = HealthReport(status=HealthStatus.HEALTHY)

        decision = decide_trainability(item)

        self.assertTrue(decision.trainable)
        self.assertIn(TrainingPurpose.SFT, decision.purposes)

    def test_system_failure_is_rejected_even_with_zero_reward(self) -> None:
        item = trajectory()
        failure = FailureEvidence(
            domain=FailureDomain.ENVIRONMENT,
            code="reset_failed",
            message="reset failed",
        )
        item.termination = Termination(
            kind=TerminationKind.SYSTEM_FAILURE,
            reason="reset_failed",
            failure=failure,
        )
        item.reward = RewardResult(
            execution_valid=True,
            score=0,
            verifier_id="test",
            verifier_version="1",
        )
        item.system_health = HealthReport(status=HealthStatus.UNHEALTHY)

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertTrue(decision.system_failure)
