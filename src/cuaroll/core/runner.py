"""Episode lifecycle and append-only trace production."""

from __future__ import annotations

import time
from datetime import timezone

from cuaroll.core.gate import decide_trainability
from cuaroll.core.ports import (
    ActionParser,
    EnvironmentAdapter,
    PolicyBackend,
    PromptBuilder,
    Verifier,
)
from cuaroll.schema import (
    CUATrajectory,
    EventKind,
    FailureDomain,
    FailureEvidence,
    Finish,
    HealthReport,
    HealthStatus,
    PolicySpec,
    RewardResult,
    StepTiming,
    StepTrace,
    TaskSpec,
    Termination,
    TerminationKind,
)
from cuaroll.schema.trajectory import utc_now
from cuaroll.trace import EventRecorder


class EpisodeRunner:
    """Run one policy in one environment and finalize a trustworthy trajectory."""

    def __init__(
        self,
        *,
        environment: EnvironmentAdapter,
        policy_backend: PolicyBackend,
        prompt_builder: PromptBuilder,
        action_parser: ActionParser,
        verifier: Verifier,
        max_steps: int = 1,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.environment = environment
        self.policy_backend = policy_backend
        self.prompt_builder = prompt_builder
        self.action_parser = action_parser
        self.verifier = verifier
        self.max_steps = max_steps

    async def run(
        self,
        *,
        task: TaskSpec,
        policy: PolicySpec,
        recorder: EventRecorder,
    ) -> CUATrajectory:
        trajectory = CUATrajectory(
            trajectory_id=recorder.trajectory_id,
            task=task,
            environment=self.environment.spec,
            policy=policy,
        )
        recorder.record(EventKind.EPISODE_STARTED, {"task": task, "policy": policy})
        handle = None
        last_health: HealthReport | None = None

        try:
            handle = await self.environment.acquire(task)
            recorder.record(EventKind.ENVIRONMENT_ACQUIRED, {"environment": self.environment.spec})
            reset_result = await self.environment.reset(handle, task)
            recorder.record(EventKind.ENVIRONMENT_RESET, reset_result)

            last_health = await self.environment.health(handle)
            recorder.record(EventKind.HEALTH_CHECKED, {"phase": "preflight", "report": last_health})
            if not last_health.is_healthy:
                failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="preflight_unhealthy",
                    message="Environment failed the preflight health check",
                    retriable=True,
                )
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=failure.code,
                    failure=failure,
                )
            else:
                await self._run_steps(trajectory, recorder, handle)

            if trajectory.termination is None:
                trajectory.termination = Termination(
                    kind=TerminationKind.BUDGET_EXHAUSTED,
                    reason="maximum step budget reached",
                    step_id=max(len(trajectory.steps) - 1, 0),
                )

            if trajectory.termination.kind != TerminationKind.SYSTEM_FAILURE:
                try:
                    trajectory.reward = await self.verifier.evaluate(task, handle)
                except Exception as exc:
                    failure = FailureEvidence(
                        domain=FailureDomain.VERIFIER,
                        code="verifier_exception",
                        message=str(exc),
                        retriable=True,
                    )
                    trajectory.reward = RewardResult(
                        execution_valid=False,
                        score=None,
                        verifier_id=type(self.verifier).__name__,
                        verifier_version="unknown",
                        failure=failure,
                    )
                    trajectory.termination = Termination(
                        kind=TerminationKind.SYSTEM_FAILURE,
                        reason=failure.code,
                        step_id=max(len(trajectory.steps) - 1, 0),
                        failure=failure,
                    )
                recorder.record(EventKind.VERIFIER_RAN, trajectory.reward)

            if (
                trajectory.reward is not None
                and trajectory.reward.execution_valid
                and trajectory.reward.score is not None
                and trajectory.reward.score > 0
                and trajectory.termination.kind
                not in {TerminationKind.SYSTEM_FAILURE, TerminationKind.POLICY_FAILURE}
            ):
                trajectory.termination = Termination(
                    kind=TerminationKind.SUCCESS,
                    reason="verifier returned a positive score",
                    step_id=max(len(trajectory.steps) - 1, 0),
                )

        except Exception as exc:
            failure = FailureEvidence(
                domain=FailureDomain.RUNTIME,
                code="episode_exception",
                message=str(exc),
                retriable=True,
                details={"exception_type": type(exc).__name__},
            )
            trajectory.termination = Termination(
                kind=TerminationKind.SYSTEM_FAILURE,
                reason=failure.code,
                step_id=max(len(trajectory.steps) - 1, 0) if trajectory.steps else None,
                failure=failure,
            )
            recorder.record(EventKind.ERROR, failure)
        finally:
            if handle is not None:
                try:
                    await self.environment.release(handle)
                except Exception as exc:
                    failure = FailureEvidence(
                        domain=FailureDomain.ENVIRONMENT,
                        code="environment_release_failed",
                        message=str(exc),
                        retriable=True,
                    )
                    recorder.record(EventKind.ERROR, failure)
                    if trajectory.termination is None or (
                        trajectory.termination.kind != TerminationKind.SYSTEM_FAILURE
                    ):
                        trajectory.termination = Termination(
                            kind=TerminationKind.SYSTEM_FAILURE,
                            reason=failure.code,
                            failure=failure,
                        )

        trajectory.system_health = last_health or HealthReport(status=HealthStatus.UNKNOWN)
        trajectory.trainability = decide_trainability(trajectory)
        trajectory.finalized_at = utc_now().astimezone(timezone.utc)
        recorder.record(EventKind.EPISODE_TERMINATED, trajectory.termination)
        recorder.record(EventKind.TRAINABILITY_DECIDED, trajectory.trainability)
        recorder.finalize(trajectory)
        return trajectory

    async def _run_steps(
        self,
        trajectory: CUATrajectory,
        recorder: EventRecorder,
        handle: object,
    ) -> None:
        for step_id in range(self.max_steps):
            capture_started = time.perf_counter()
            observation = await self.environment.observe(handle)
            capture_ms = (time.perf_counter() - capture_started) * 1000
            recorder.record(EventKind.OBSERVATION_CAPTURED, observation)
            if all(
                existing.sha256 != observation.screenshot.sha256
                for existing in trajectory.artifact_manifest.artifacts
            ):
                trajectory.artifact_manifest.artifacts.append(observation.screenshot)

            health_before = await self.environment.health(handle)
            recorder.record(
                EventKind.HEALTH_CHECKED,
                {"phase": "before_action", "step_id": step_id, "report": health_before},
            )
            if not health_before.is_healthy:
                failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="before_action_unhealthy",
                    message="Environment was unhealthy before policy execution",
                    retriable=True,
                )
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=failure.code,
                    step_id=step_id,
                    failure=failure,
                )
                recorder.record(EventKind.ERROR, failure)
                return
            request = self.prompt_builder.build(
                task=trajectory.task,
                observation=observation,
                history=trajectory.steps,
            )
            recorder.record(EventKind.POLICY_REQUESTED, request)
            step = StepTrace(
                step_id=step_id,
                observation=observation,
                policy_request=request,
                health_before=health_before,
                timing=StepTiming(capture_ms=capture_ms),
            )

            try:
                response = await self.policy_backend.generate(request)
                step.policy_response = response
                step.timing.model_ms = response.latency_ms
                recorder.record(EventKind.POLICY_RESPONDED, response)
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.MODEL_SERVICE,
                    code="model_request_failed",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                step.failure = failure
                trajectory.steps.append(step)
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=failure.code,
                    step_id=step_id,
                    failure=failure,
                )
                recorder.record(EventKind.ERROR, failure)
                return

            parse_started = time.perf_counter()
            try:
                action = self.action_parser.parse(response, observation)
                step.parsed_action = action
                step.timing.parse_ms = (time.perf_counter() - parse_started) * 1000
                recorder.record(EventKind.ACTION_PARSED, action)
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.POLICY,
                    code="invalid_action_output",
                    message=str(exc),
                    retriable=False,
                    details={"exception_type": type(exc).__name__},
                )
                step.failure = failure
                step.timing.parse_ms = (time.perf_counter() - parse_started) * 1000
                trajectory.steps.append(step)
                trajectory.termination = Termination(
                    kind=TerminationKind.POLICY_FAILURE,
                    reason=failure.code,
                    step_id=step_id,
                    failure=failure,
                )
                recorder.record(EventKind.ERROR, failure)
                return

            try:
                execution = await self.environment.execute(handle, action)
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.EXECUTOR,
                    code="action_execution_failed",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                step.failure = failure
                trajectory.steps.append(step)
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=failure.code,
                    step_id=step_id,
                    failure=failure,
                )
                recorder.record(EventKind.ERROR, failure)
                return
            step.execution = execution
            step.timing.execute_ms = execution.latency_ms
            recorder.record(EventKind.ACTION_EXECUTED, execution)
            health_after = await self.environment.health(handle)
            step.health_after = health_after
            recorder.record(
                EventKind.HEALTH_CHECKED,
                {"phase": "after_action", "step_id": step_id, "report": health_after},
            )
            trajectory.steps.append(step)

            if not health_after.is_healthy:
                failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="post_action_unhealthy",
                    message="Environment became unhealthy after action execution",
                    retriable=True,
                )
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=failure.code,
                    step_id=step_id,
                    failure=failure,
                )
                return
            if execution.failure is not None:
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=execution.failure.code,
                    step_id=step_id,
                    failure=execution.failure,
                )
                return
            if isinstance(action, Finish):
                trajectory.termination = Termination(
                    kind=TerminationKind.COMPLETED,
                    reason=action.reason or "policy emitted finish",
                    step_id=step_id,
                )
                return
