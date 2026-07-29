"""Episode lifecycle and append-only trace production."""

from __future__ import annotations

import asyncio
import time
from datetime import timezone

from cuaroll.core.action_validation import action_coordinate_errors
from cuaroll.core.errors import PolicyOutputError
from cuaroll.core.gate import decide_trainability
from cuaroll.core.ports import (
    ActionParser,
    EnvironmentAdapter,
    PolicyBackend,
    PromptBuilder,
    Verifier,
)
from cuaroll.core.provenance import (
    policy_generation_provenance_errors,
    policy_input_provenance_errors,
)
from cuaroll.schema import (
    CUATrajectory,
    EventKind,
    FailureDomain,
    FailureEvidence,
    Finish,
    HealthEvidence,
    HealthReport,
    HealthStatus,
    HealthSummary,
    PolicySpec,
    RewardOutcome,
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
    """Run one policy in one environment and finalize an auditable trajectory."""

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
        cancellation: asyncio.CancelledError | None = None

        try:
            try:
                handle = await self.environment.acquire(task)
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="environment_acquire_failed",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                )
            if handle is not None and trajectory.termination is None:
                recorder.record(
                    EventKind.ENVIRONMENT_ACQUIRED,
                    {"environment": self.environment.spec},
                )
                try:
                    reset_result = await self.environment.reset(handle, task)
                except Exception as exc:
                    failure = FailureEvidence(
                        domain=FailureDomain.ENVIRONMENT,
                        code="environment_reset_failed",
                        message=str(exc),
                        retriable=True,
                        details={"exception_type": type(exc).__name__},
                    )
                    self._record_failure(
                        trajectory,
                        recorder,
                        failure,
                        termination_kind=TerminationKind.SYSTEM_FAILURE,
                    )
                else:
                    recorder.record(EventKind.ENVIRONMENT_RESET, reset_result)

            if handle is not None and trajectory.termination is None:
                try:
                    trajectory.preflight_health = await self.environment.health(handle)
                except Exception as exc:
                    failure = FailureEvidence(
                        domain=FailureDomain.ENVIRONMENT,
                        code="preflight_health_check_failed",
                        message=str(exc),
                        retriable=True,
                        details={"exception_type": type(exc).__name__},
                    )
                    trajectory.preflight_health = HealthReport(
                        status=HealthStatus.UNKNOWN,
                        evidence=[
                            HealthEvidence(
                                probe="preflight_health",
                                ok=False,
                                message=str(exc),
                            )
                        ],
                    )
                    recorder.record(
                        EventKind.HEALTH_CHECKED,
                        {"phase": "preflight", "report": trajectory.preflight_health},
                    )
                    self._record_failure(
                        trajectory,
                        recorder,
                        failure,
                        termination_kind=TerminationKind.SYSTEM_FAILURE,
                    )
                else:
                    recorder.record(
                        EventKind.HEALTH_CHECKED,
                        {"phase": "preflight", "report": trajectory.preflight_health},
                    )
                    if not trajectory.preflight_health.is_healthy:
                        failure = FailureEvidence(
                            domain=FailureDomain.ENVIRONMENT,
                            code="preflight_unhealthy",
                            message="Environment failed the preflight health check",
                            retriable=True,
                        )
                        self._record_failure(
                            trajectory,
                            recorder,
                            failure,
                            termination_kind=TerminationKind.SYSTEM_FAILURE,
                        )

            if handle is not None and trajectory.termination is None:
                await self._run_steps(trajectory, recorder, handle)

            if trajectory.termination is None:
                trajectory.termination = Termination(
                    kind=TerminationKind.BUDGET_EXHAUSTED,
                    reason="maximum step budget reached",
                    step_id=max(len(trajectory.steps) - 1, 0),
                )

            if (
                handle is not None
                and trajectory.termination.kind != TerminationKind.SYSTEM_FAILURE
            ):
                await self._run_verifier(trajectory, recorder, task, handle)

        except asyncio.CancelledError as exc:
            cancellation = exc
            failure = FailureEvidence(
                domain=FailureDomain.RUNTIME,
                code="episode_cancelled",
                message="Episode execution was cancelled",
                retriable=True,
            )
            trajectory.incidents.append(failure)
            trajectory.termination = Termination(
                kind=TerminationKind.CANCELLED,
                reason=failure.code,
                step_id=max(len(trajectory.steps) - 1, 0) if trajectory.steps else None,
                failure=failure,
            )
            recorder.record(EventKind.ERROR, failure)
        except Exception as exc:
            failure = FailureEvidence(
                domain=FailureDomain.RUNTIME,
                code="episode_exception",
                message=str(exc),
                retriable=True,
                details={"exception_type": type(exc).__name__},
            )
            self._record_failure(
                trajectory,
                recorder,
                failure,
                termination_kind=TerminationKind.SYSTEM_FAILURE,
                step_id=max(len(trajectory.steps) - 1, 0) if trajectory.steps else None,
            )
        finally:
            if handle is not None:
                try:
                    await self._capture_final_health(trajectory, recorder, handle)
                except asyncio.CancelledError as exc:
                    cancellation = cancellation or exc
                    failure = FailureEvidence(
                        domain=FailureDomain.RUNTIME,
                        code="final_health_check_cancelled",
                        message="Cancellation interrupted the final health check",
                        retriable=True,
                    )
                    trajectory.final_health = HealthReport(
                        status=HealthStatus.UNKNOWN,
                        evidence=[
                            HealthEvidence(
                                probe="final_health",
                                ok=False,
                                message=failure.message,
                            )
                        ],
                    )
                    trajectory.incidents.append(failure)
                    recorder.record(EventKind.ERROR, failure)
                try:
                    await self.environment.release(handle)
                except asyncio.CancelledError as exc:
                    cancellation = cancellation or exc
                    failure = FailureEvidence(
                        domain=FailureDomain.ENVIRONMENT,
                        code="environment_release_cancelled",
                        message="Cancellation interrupted environment release",
                        retriable=True,
                    )
                    trajectory.incidents.append(failure)
                    recorder.record(EventKind.ERROR, failure)
                except Exception as exc:
                    failure = FailureEvidence(
                        domain=FailureDomain.ENVIRONMENT,
                        code="environment_release_failed",
                        message=str(exc),
                        retriable=True,
                        details={"exception_type": type(exc).__name__},
                    )
                    # Release is cleanup. Preserve the primary episode outcome and
                    # retain this as a secondary incident that blocks training.
                    trajectory.incidents.append(failure)
                    recorder.record(EventKind.ERROR, failure)

        if trajectory.termination is None:
            failure = FailureEvidence(
                domain=FailureDomain.RUNTIME,
                code="termination_missing",
                message="Episode ended without a primary termination outcome",
                retriable=False,
            )
            self._record_failure(
                trajectory,
                recorder,
                failure,
                termination_kind=TerminationKind.SYSTEM_FAILURE,
            )

        trajectory.health_summary = self._summarize_health(trajectory)
        trajectory.artifact_integrity = recorder.verify_artifacts(
            trajectory.artifact_manifest.artifacts
        )
        trajectory.trainability = decide_trainability(trajectory)
        trajectory.finalized_at = utc_now().astimezone(timezone.utc)
        recorder.record(
            EventKind.EPISODE_TERMINATED,
            {"termination": trajectory.termination},
        )
        recorder.record(
            EventKind.TRAINABILITY_DECIDED,
            {"decision": trajectory.trainability},
        )
        recorder.finalize(trajectory)

        if cancellation is not None:
            raise cancellation
        return trajectory

    async def _run_verifier(
        self,
        trajectory: CUATrajectory,
        recorder: EventRecorder,
        task: TaskSpec,
        handle: object,
    ) -> None:
        try:
            trajectory.reward = await self.verifier.evaluate(task, handle)
        except Exception as exc:
            failure = FailureEvidence(
                domain=FailureDomain.VERIFIER,
                code="verifier_exception",
                message=str(exc),
                retriable=True,
                details={"exception_type": type(exc).__name__},
            )
            trajectory.reward = RewardResult(
                execution_valid=False,
                score=None,
                outcome=RewardOutcome.UNKNOWN,
                verifier_id=type(self.verifier).__name__,
                verifier_version="unknown",
                failure=failure,
            )
            trajectory.incidents.append(failure)
            recorder.record(EventKind.ERROR, failure)
            if trajectory.termination is None or trajectory.termination.kind not in {
                TerminationKind.POLICY_FAILURE,
                TerminationKind.CANCELLED,
            }:
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=failure.code,
                    step_id=max(len(trajectory.steps) - 1, 0),
                    failure=failure,
                )
        recorder.record(EventKind.VERIFIER_RAN, {"reward": trajectory.reward})

        if (
            trajectory.reward is not None
            and trajectory.reward.execution_valid
            and trajectory.reward.outcome == RewardOutcome.SUCCESS
            and trajectory.termination is not None
            and trajectory.termination.kind
            not in {
                TerminationKind.SYSTEM_FAILURE,
                TerminationKind.POLICY_FAILURE,
                TerminationKind.CANCELLED,
            }
        ):
            trajectory.termination = Termination(
                kind=TerminationKind.SUCCESS,
                reason="verifier returned an explicit success outcome",
                step_id=max(len(trajectory.steps) - 1, 0),
            )

    async def _capture_final_health(
        self,
        trajectory: CUATrajectory,
        recorder: EventRecorder,
        handle: object,
    ) -> None:
        try:
            trajectory.final_health = await self.environment.health(handle)
        except Exception as exc:
            failure = FailureEvidence(
                domain=FailureDomain.ENVIRONMENT,
                code="final_health_check_failed",
                message=str(exc),
                retriable=True,
                details={"exception_type": type(exc).__name__},
            )
            trajectory.final_health = HealthReport(
                status=HealthStatus.UNKNOWN,
                evidence=[
                    HealthEvidence(
                        probe="final_health",
                        ok=False,
                        message=str(exc),
                    )
                ],
            )
            trajectory.incidents.append(failure)
            recorder.record(EventKind.ERROR, failure)
            if trajectory.termination is None or trajectory.termination.kind not in {
                TerminationKind.POLICY_FAILURE,
                TerminationKind.CANCELLED,
            }:
                trajectory.termination = Termination(
                    kind=TerminationKind.SYSTEM_FAILURE,
                    reason=failure.code,
                    step_id=max(len(trajectory.steps) - 1, 0) if trajectory.steps else None,
                    failure=failure,
                )
        recorder.record(
            EventKind.HEALTH_CHECKED,
            {"phase": "final", "report": trajectory.final_health},
        )

        if (
            trajectory.final_health is not None
            and not trajectory.final_health.is_healthy
            and trajectory.termination is not None
            and trajectory.termination.kind
            not in {
                TerminationKind.SYSTEM_FAILURE,
                TerminationKind.POLICY_FAILURE,
                TerminationKind.CANCELLED,
            }
        ):
            failure = FailureEvidence(
                domain=FailureDomain.ENVIRONMENT,
                code="final_health_unhealthy",
                message="Environment failed the final health check",
                retriable=True,
                details={"status": trajectory.final_health.status.value},
            )
            trajectory.incidents.append(failure)
            trajectory.termination = Termination(
                kind=TerminationKind.SYSTEM_FAILURE,
                reason=failure.code,
                step_id=max(len(trajectory.steps) - 1, 0) if trajectory.steps else None,
                failure=failure,
            )
            recorder.record(EventKind.ERROR, failure)

    @staticmethod
    def _summarize_health(trajectory: CUATrajectory) -> HealthSummary:
        reports = [
            report
            for report in (
                trajectory.preflight_health,
                *(
                    report
                    for step in trajectory.steps
                    for report in (step.health_before, step.health_after)
                ),
                trajectory.final_health,
            )
            if report is not None
        ]
        non_healthy = [
            report.status
            for report in reports
            if report.status != HealthStatus.HEALTHY
        ]
        return HealthSummary(
            reports_checked=len(reports),
            all_required_checks_healthy=bool(reports) and not non_healthy,
            preflight_status=(
                trajectory.preflight_health.status
                if trajectory.preflight_health is not None
                else None
            ),
            final_status=(
                trajectory.final_health.status
                if trajectory.final_health is not None
                else None
            ),
            non_healthy_statuses=non_healthy,
        )

    @staticmethod
    def _record_failure(
        trajectory: CUATrajectory,
        recorder: EventRecorder,
        failure: FailureEvidence,
        *,
        termination_kind: TerminationKind,
        step_id: int | None = None,
    ) -> None:
        trajectory.incidents.append(failure)
        trajectory.termination = Termination(
            kind=termination_kind,
            reason=failure.code,
            step_id=step_id,
            failure=failure,
        )
        recorder.record(EventKind.ERROR, failure)

    async def _run_steps(
        self,
        trajectory: CUATrajectory,
        recorder: EventRecorder,
        handle: object,
    ) -> None:
        for step_id in range(self.max_steps):
            capture_started = time.perf_counter()
            try:
                observation = await self.environment.observe(handle)
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="observation_capture_failed",
                    message=str(exc),
                    retriable=True,
                    details={
                        "exception_type": type(exc).__name__,
                        "attempted_step_id": step_id,
                    },
                )
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                )
                return
            capture_ms = (time.perf_counter() - capture_started) * 1000
            if all(
                existing.sha256 != observation.screenshot.sha256
                for existing in trajectory.artifact_manifest.artifacts
            ):
                trajectory.artifact_manifest.artifacts.append(observation.screenshot)

            health_failure: FailureEvidence | None = None
            try:
                health_before = await self.environment.health(handle)
            except Exception as exc:
                health_failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="before_action_health_check_failed",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                health_before = HealthReport(
                    status=HealthStatus.UNKNOWN,
                    evidence=[
                        HealthEvidence(
                            probe="before_action_health",
                            ok=False,
                            message=str(exc),
                        )
                    ],
                )
            recorder.record(
                EventKind.HEALTH_CHECKED,
                {"phase": "before_action", "step_id": step_id, "report": health_before},
            )
            step = StepTrace(
                step_id=step_id,
                observation=observation,
                health_before=health_before,
                timing=StepTiming(capture_ms=capture_ms),
            )
            trajectory.steps.append(step)
            recorder.record(
                EventKind.OBSERVATION_CAPTURED,
                {"step_id": step_id, "observation": observation},
            )
            if health_failure is not None:
                step.failure = health_failure
                self._record_failure(
                    trajectory,
                    recorder,
                    health_failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return
            if not health_before.is_healthy:
                failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="before_action_unhealthy",
                    message="Environment was unhealthy before policy execution",
                    retriable=True,
                )
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return

            try:
                request = self.prompt_builder.build(
                    task=trajectory.task,
                    observation=observation,
                    history=trajectory.steps[:-1],
                )
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.RUNTIME,
                    code="prompt_builder_exception",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                step.failure = failure
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return
            step.policy_request = request
            recorder.record(
                EventKind.POLICY_REQUESTED,
                {"step_id": step_id, "request": request},
            )
            if request.model != trajectory.policy.model:
                failure = FailureEvidence(
                    domain=FailureDomain.RUNTIME,
                    code="policy_request_model_mismatch",
                    message=(
                        f"Policy spec declares {trajectory.policy.model}, "
                        f"but the request targets {request.model}"
                    ),
                    retriable=False,
                )
                step.failure = failure
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return
            provenance_errors = policy_input_provenance_errors(
                request,
                current_observation=observation,
                available_observations=[
                    existing_step.observation for existing_step in trajectory.steps
                ],
                artifact_manifest=trajectory.artifact_manifest,
            )
            if provenance_errors:
                failure = FailureEvidence(
                    domain=FailureDomain.RUNTIME,
                    code="policy_request_provenance_invalid",
                    message="Policy request image provenance is invalid",
                    retriable=False,
                    details={"reasons": provenance_errors},
                )
                step.failure = failure
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return

            try:
                response = await self.policy_backend.generate(request)
                step.policy_response = response
                step.timing.model_ms = response.latency_ms
                recorder.record(
                    EventKind.POLICY_RESPONDED,
                    {"step_id": step_id, "response": response},
                )
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.MODEL_SERVICE,
                    code="model_request_failed",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                step.failure = failure
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return

            if response.request_id != request.request_id:
                failure = FailureEvidence(
                    domain=FailureDomain.MODEL_SERVICE,
                    code="request_response_mismatch",
                    message=(
                        f"Expected response for {request.request_id}, "
                        f"got {response.request_id}"
                    ),
                    retriable=True,
                )
                step.failure = failure
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return

            if response.generation_provenance is not None:
                generation_errors = policy_generation_provenance_errors(
                    policy=trajectory.policy,
                    request=request,
                    response=response,
                )
                if generation_errors:
                    policy_configuration_invalid = any(
                        error.startswith("policy_")
                        for error in generation_errors
                    )
                    failure = FailureEvidence(
                        domain=(
                            FailureDomain.RUNTIME
                            if policy_configuration_invalid
                            else FailureDomain.MODEL_SERVICE
                        ),
                        code="policy_generation_provenance_invalid",
                        message="Native generation provenance is inconsistent",
                        retriable=not policy_configuration_invalid,
                        details={"reasons": generation_errors},
                    )
                    step.failure = failure
                    self._record_failure(
                        trajectory,
                        recorder,
                        failure,
                        termination_kind=TerminationKind.SYSTEM_FAILURE,
                        step_id=step_id,
                    )
                    return

            parse_started = time.perf_counter()
            try:
                action = self.action_parser.parse(response, observation)
                step.parsed_action = action
                step.timing.parse_ms = (time.perf_counter() - parse_started) * 1000
                recorder.record(
                    EventKind.ACTION_PARSED,
                    {"step_id": step_id, "action": action},
                )
            except PolicyOutputError as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.POLICY,
                    code="invalid_action_output",
                    message=str(exc),
                    retriable=False,
                    details={"exception_type": type(exc).__name__},
                )
                step.failure = failure
                step.timing.parse_ms = (time.perf_counter() - parse_started) * 1000
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.POLICY_FAILURE,
                    step_id=step_id,
                )
                return
            except Exception as exc:
                failure = FailureEvidence(
                    domain=FailureDomain.PARSER,
                    code="action_parser_exception",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                step.failure = failure
                step.timing.parse_ms = (time.perf_counter() - parse_started) * 1000
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return

            coordinate_errors = action_coordinate_errors(action, observation)
            if coordinate_errors:
                missing_runtime_geometry = any(
                    error == "observation_dimensions_missing"
                    or error.endswith("_geometry_unavailable")
                    for error in coordinate_errors
                )
                failure = FailureEvidence(
                    domain=(
                        FailureDomain.RUNTIME
                        if missing_runtime_geometry
                        else FailureDomain.POLICY
                    ),
                    code=(
                        "action_coordinate_geometry_unavailable"
                        if missing_runtime_geometry
                        else "action_coordinates_invalid"
                    ),
                    message=(
                        "Runtime geometry cannot validate parsed action coordinates"
                        if missing_runtime_geometry
                        else (
                            "Parsed action coordinates are unsafe for the current "
                            "observation"
                        )
                    ),
                    retriable=missing_runtime_geometry,
                    details={
                        "reasons": coordinate_errors,
                        "observation_width": observation.screenshot.width,
                        "observation_height": observation.screenshot.height,
                    },
                )
                step.failure = failure
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=(
                        TerminationKind.SYSTEM_FAILURE
                        if missing_runtime_geometry
                        else TerminationKind.POLICY_FAILURE
                    ),
                    step_id=step_id,
                )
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
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return
            step.execution = execution
            step.timing.execute_ms = execution.latency_ms
            recorder.record(
                EventKind.ACTION_EXECUTED,
                {"step_id": step_id, "execution": execution},
            )

            if not execution.accepted or execution.failure is not None:
                failure = execution.failure or FailureEvidence(
                    domain=FailureDomain.EXECUTOR,
                    code="action_execution_rejected",
                    message="Environment rejected the action without failure evidence",
                    retriable=True,
                )
                step.failure = failure
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return

            health_after_failure: FailureEvidence | None = None
            try:
                health_after = await self.environment.health(handle)
            except Exception as exc:
                health_after_failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="after_action_health_check_failed",
                    message=str(exc),
                    retriable=True,
                    details={"exception_type": type(exc).__name__},
                )
                health_after = HealthReport(
                    status=HealthStatus.UNKNOWN,
                    evidence=[
                        HealthEvidence(
                            probe="after_action_health",
                            ok=False,
                            message=str(exc),
                        )
                    ],
                )
            step.health_after = health_after
            recorder.record(
                EventKind.HEALTH_CHECKED,
                {"phase": "after_action", "step_id": step_id, "report": health_after},
            )

            if health_after_failure is not None:
                step.failure = health_after_failure
                self._record_failure(
                    trajectory,
                    recorder,
                    health_after_failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return
            if not health_after.is_healthy:
                failure = FailureEvidence(
                    domain=FailureDomain.ENVIRONMENT,
                    code="post_action_unhealthy",
                    message="Environment became unhealthy after action execution",
                    retriable=True,
                )
                self._record_failure(
                    trajectory,
                    recorder,
                    failure,
                    termination_kind=TerminationKind.SYSTEM_FAILURE,
                    step_id=step_id,
                )
                return
            if isinstance(action, Finish):
                trajectory.termination = Termination(
                    kind=TerminationKind.COMPLETED,
                    reason=action.reason or "policy emitted finish",
                    step_id=step_id,
                )
                return
