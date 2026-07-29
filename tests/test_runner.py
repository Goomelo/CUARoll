from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from cuaroll.adapters.env import StaticScreenshotEnvironment
from cuaroll.adapters.models.opencua import (
    ActionParseError,
    OpenCUAActionParser,
    OpenCUAPromptBuilder,
)
from cuaroll.adapters.verifier import OfflineVerifier
from cuaroll.core import EpisodeRunner, raw_text_sha256
from cuaroll.schema import (
    Action,
    Click,
    CoordinateSpace,
    CUATrajectory,
    ExecutionResult,
    FailureDomain,
    FailureEvidence,
    HealthReport,
    HealthStatus,
    Observation,
    Point,
    PolicyGenerationProvenance,
    PolicyImageInput,
    PolicyImageRole,
    PolicyRequest,
    PolicyResponse,
    PolicySpec,
    RewardOutcome,
    RewardResult,
    SampledToken,
    StepTrace,
    TaskSpec,
    TerminationKind,
    TrainingPurpose,
)
from cuaroll.trace import EventRecorder, LocalArtifactStore, validate_run


class FakePolicy:
    def __init__(self, raw_text: str = "Action: click(10, 20)") -> None:
        self.raw_text = raw_text

    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        return PolicyResponse(
            request_id=request.request_id,
            raw_text=self.raw_text,
            latency_ms=2,
        )


class FailingPolicy:
    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        del request
        raise TimeoutError("model server timed out")


class CountingPolicy(FakePolicy):
    def __init__(self) -> None:
        super().__init__()
        self.generate_calls = 0

    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        self.generate_calls += 1
        return await super().generate(request)


class MismatchedPolicy:
    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        del request
        return PolicyResponse(
            request_id="req_stale",
            raw_text="Action: click(10, 20)",
            latency_ms=1,
        )


class InvalidGenerationProvenancePolicy:
    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        raw_text = "Action: click(10, 20)"
        return PolicyResponse(
            request_id=request.request_id,
            raw_text=raw_text,
            generation_provenance=PolicyGenerationProvenance(
                policy_checkpoint="checkpoint-1",
                backend="test-backend",
                backend_version="1.2.3",
                tokenizer_id="test-tokenizer",
                tokenizer_revision="revision-1",
                request_sha256="0" * 64,
                raw_text_sha256=raw_text_sha256(raw_text),
                sampled_tokens=[SampledToken(token_id=42, logprob=-0.1)],
            ),
            latency_ms=1,
        )


class CancellablePolicy:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        self.started.set()
        await asyncio.sleep(60)
        return PolicyResponse(
            request_id=request.request_id,
            raw_text="Action: click(10, 20)",
            latency_ms=1,
        )


class PolicyFailureParser:
    def parse(self, response: PolicyResponse, observation: object) -> object:
        del response, observation
        raise ActionParseError("model emitted an unsupported action")


class BuggyParser:
    def parse(self, response: PolicyResponse, observation: object) -> object:
        del response, observation
        raise TypeError("internal parser bug")


class FixedActionParser:
    def __init__(self, action: Action) -> None:
        self.action = action

    def parse(self, response: PolicyResponse, observation: object) -> Action:
        del response, observation
        return self.action


class InvalidProvenancePromptBuilder:
    def build(
        self,
        task: TaskSpec,
        observation: Observation,
        history: Sequence[StepTrace],
    ) -> PolicyRequest:
        del task, history
        return PolicyRequest(
            model="fake",
            user_prompt="act",
            image_inputs=[
                PolicyImageInput(
                    artifact=observation.screenshot,
                    role=PolicyImageRole.CURRENT,
                    source_observation_id="obs_wrong",
                )
            ],
        )


class WrongModelPromptBuilder:
    def build(
        self,
        task: TaskSpec,
        observation: Observation,
        history: Sequence[StepTrace],
    ) -> PolicyRequest:
        del task, history
        return PolicyRequest(
            model="different-model",
            user_prompt="act",
            image_inputs=[
                PolicyImageInput(
                    artifact=observation.screenshot,
                    role=PolicyImageRole.CURRENT,
                    source_observation_id=observation.observation_id,
                )
            ],
        )


class PartialVerifier:
    async def evaluate(self, task: TaskSpec, handle: object) -> RewardResult:
        del task, handle
        return RewardResult(
            execution_valid=True,
            score=0.5,
            outcome=RewardOutcome.PARTIAL,
            verifier_id="partial",
            verifier_version="1",
        )


class SuccessVerifier:
    async def evaluate(self, task: TaskSpec, handle: object) -> RewardResult:
        del task, handle
        return RewardResult(
            execution_valid=True,
            score=1,
            outcome=RewardOutcome.SUCCESS,
            verifier_id="success",
            verifier_version="1",
        )


class LiveStaticEnvironment(StaticScreenshotEnvironment):
    async def execute(self, handle: object, action: object) -> ExecutionResult:
        del handle
        return ExecutionResult(
            accepted=True,
            dry_run=False,
            executed_events=[{"action": repr(action)}],
            latency_ms=1,
        )


class CountingExecutionEnvironment(StaticScreenshotEnvironment):
    def __init__(self, image_path: Path, artifact_store: LocalArtifactStore) -> None:
        super().__init__(image_path, artifact_store)
        self.execute_calls = 0

    async def execute(self, handle: object, action: object) -> ExecutionResult:
        self.execute_calls += 1
        return await super().execute(handle, action)


class AcquireFailEnvironment(StaticScreenshotEnvironment):
    async def acquire(self, task: TaskSpec) -> object:
        del task
        raise OSError("VM lease unavailable")


class ResetFailEnvironment(StaticScreenshotEnvironment):
    async def reset(self, handle: object, task: TaskSpec) -> dict[str, object]:
        del handle, task
        raise OSError("snapshot reset failed")


class ObserveFailEnvironment(StaticScreenshotEnvironment):
    async def observe(self, handle: object) -> object:
        del handle
        raise OSError("screen capture failed")


class PreflightHealthFailEnvironment(StaticScreenshotEnvironment):
    def __init__(self, image_path: Path, artifact_store: LocalArtifactStore) -> None:
        super().__init__(image_path, artifact_store)
        self.health_calls = 0

    async def health(self, handle: object) -> HealthReport:
        self.health_calls += 1
        if self.health_calls == 1:
            raise OSError("health probe failed")
        return await super().health(handle)


class RejectedEnvironment(StaticScreenshotEnvironment):
    async def execute(self, handle: object, action: object) -> ExecutionResult:
        del handle, action
        return ExecutionResult(
            accepted=False,
            dry_run=False,
            failure=FailureEvidence(
                domain=FailureDomain.EXECUTOR,
                code="executor_rejected",
                message="injection was refused",
            ),
        )


class ReleaseFailEnvironment(LiveStaticEnvironment):
    async def release(self, handle: object) -> None:
        del handle
        raise RuntimeError("release failed")


class CancellableReleaseEnvironment(StaticScreenshotEnvironment):
    def __init__(self, image_path: Path, artifact_store: LocalArtifactStore) -> None:
        super().__init__(image_path, artifact_store)
        self.release_started = asyncio.Event()

    async def release(self, handle: object) -> None:
        del handle
        self.release_started.set()
        await asyncio.sleep(60)


class DegradedFinalEnvironment(StaticScreenshotEnvironment):
    def __init__(self, image_path: Path, artifact_store: LocalArtifactStore) -> None:
        super().__init__(image_path, artifact_store)
        self.health_calls = 0

    async def health(self, handle: object) -> HealthReport:
        del handle
        self.health_calls += 1
        status = (
            HealthStatus.DEGRADED
            if self.health_calls >= 4
            else HealthStatus.HEALTHY
        )
        return HealthReport(status=status)


class RunnerTests(unittest.TestCase):
    def _fixture(
        self,
        directory: str,
        environment_type: type[StaticScreenshotEnvironment] = StaticScreenshotEnvironment,
    ) -> tuple[Path, StaticScreenshotEnvironment]:
        tmp_path = Path(directory)
        image_path = tmp_path / "screen.png"
        Image.new("RGB", (100, 80), color="white").save(image_path)
        run_root = tmp_path / "run"
        store = LocalArtifactStore(run_root)
        return run_root, environment_type(image_path, store)

    @staticmethod
    def _run(
        run_root: Path,
        environment: StaticScreenshotEnvironment,
        *,
        policy_backend: object | None = None,
        prompt_builder: object | None = None,
        action_parser: object | None = None,
        verifier: object | None = None,
        policy_spec: PolicySpec | None = None,
        trajectory_id: str = "traj_test",
    ) -> CUATrajectory:
        runner = EpisodeRunner(
            environment=environment,
            policy_backend=policy_backend or FakePolicy(),
            prompt_builder=prompt_builder or OpenCUAPromptBuilder(model="fake"),
            action_parser=action_parser or OpenCUAActionParser(),
            verifier=verifier or OfflineVerifier(),
            max_steps=1,
        )
        return asyncio.run(
            runner.run(
                task=TaskSpec(task_id="task", instruction="click"),
                policy=policy_spec or PolicySpec(policy_id="fake", model="fake"),
                recorder=EventRecorder(run_root, trajectory_id),
            )
        )

    def test_offline_runner_produces_analysis_only_valid_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory)

            trajectory = self._run(run_root, environment)

            self.assertEqual(len(trajectory.steps), 1)
            assert trajectory.trainability is not None
            self.assertFalse(trajectory.trainability.trainable)
            self.assertTrue(
                trajectory.trainability.for_purpose(TrainingPurpose.ANALYSIS).admitted
            )
            self.assertIn(
                "step_0_execution_is_dry_run",
                trajectory.trainability.reasons,
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_model_service_failure_is_system_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory)

            trajectory = self._run(
                run_root,
                environment,
                policy_backend=FailingPolicy(),
                trajectory_id="traj_failure",
            )

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            self.assertEqual(trajectory.termination.kind, TerminationKind.SYSTEM_FAILURE)
            self.assertEqual(
                trajectory.termination.failure.domain,
                FailureDomain.MODEL_SERVICE,
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_mismatched_response_is_not_parsed_or_executed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, base_environment = self._fixture(
                directory,
                CountingExecutionEnvironment,
            )
            assert isinstance(base_environment, CountingExecutionEnvironment)

            trajectory = self._run(
                run_root,
                base_environment,
                policy_backend=MismatchedPolicy(),
            )

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            self.assertEqual(base_environment.execute_calls, 0)
            self.assertIsNone(trajectory.steps[0].parsed_action)
            self.assertIsNone(trajectory.steps[0].execution)
            self.assertEqual(
                trajectory.termination.failure.code,
                "request_response_mismatch",
            )
            self.assertEqual(
                trajectory.termination.failure.domain,
                FailureDomain.MODEL_SERVICE,
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_invalid_native_generation_provenance_is_not_executed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, base_environment = self._fixture(
                directory,
                CountingExecutionEnvironment,
            )
            assert isinstance(base_environment, CountingExecutionEnvironment)

            trajectory = self._run(
                run_root,
                base_environment,
                policy_backend=InvalidGenerationProvenancePolicy(),
                policy_spec=PolicySpec(
                    policy_id="fake",
                    model="fake",
                    checkpoint="checkpoint-1",
                    backend="test-backend",
                    backend_version="1.2.3",
                    tokenizer_id="test-tokenizer",
                    tokenizer_revision="revision-1",
                ),
            )

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            self.assertEqual(base_environment.execute_calls, 0)
            self.assertIsNone(trajectory.steps[0].parsed_action)
            self.assertIsNone(trajectory.steps[0].execution)
            self.assertEqual(
                trajectory.termination.failure.code,
                "policy_generation_provenance_invalid",
            )
            self.assertEqual(
                trajectory.termination.failure.domain,
                FailureDomain.MODEL_SERVICE,
            )
            self.assertIn(
                "generation_request_digest_mismatch",
                trajectory.termination.failure.details["reasons"],
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_invalid_policy_image_provenance_is_not_sent_or_executed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, base_environment = self._fixture(
                directory,
                CountingExecutionEnvironment,
            )
            assert isinstance(base_environment, CountingExecutionEnvironment)
            policy = CountingPolicy()

            trajectory = self._run(
                run_root,
                base_environment,
                policy_backend=policy,
                prompt_builder=InvalidProvenancePromptBuilder(),
            )

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            self.assertEqual(policy.generate_calls, 0)
            self.assertEqual(base_environment.execute_calls, 0)
            self.assertEqual(
                trajectory.termination.failure.code,
                "policy_request_provenance_invalid",
            )
            self.assertEqual(
                trajectory.termination.failure.domain,
                FailureDomain.RUNTIME,
            )
            self.assertIn(
                "current_image_observation_mismatch",
                trajectory.termination.failure.details["reasons"],
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_policy_request_model_mismatch_is_not_sent_or_executed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, base_environment = self._fixture(
                directory,
                CountingExecutionEnvironment,
            )
            assert isinstance(base_environment, CountingExecutionEnvironment)
            policy = CountingPolicy()

            trajectory = self._run(
                run_root,
                base_environment,
                policy_backend=policy,
                prompt_builder=WrongModelPromptBuilder(),
            )

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            self.assertEqual(policy.generate_calls, 0)
            self.assertEqual(base_environment.execute_calls, 0)
            self.assertEqual(
                trajectory.termination.failure.code,
                "policy_request_model_mismatch",
            )
            self.assertEqual(
                trajectory.termination.failure.domain,
                FailureDomain.RUNTIME,
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_unsafe_coordinates_are_rejected_before_execution(self) -> None:
        cases = (
            (
                Click(point=Point(x=-1, y=20)),
                TerminationKind.POLICY_FAILURE,
                FailureDomain.POLICY,
                "action_coordinates_invalid",
            ),
            (
                Click(point=Point(x=100, y=20)),
                TerminationKind.POLICY_FAILURE,
                FailureDomain.POLICY,
                "action_coordinates_invalid",
            ),
            (
                Click(
                    point=Point(
                        x=1.1,
                        y=0.5,
                        space=CoordinateSpace.NORMALIZED,
                    )
                ),
                TerminationKind.POLICY_FAILURE,
                FailureDomain.POLICY,
                "action_coordinates_invalid",
            ),
            (
                Click(
                    point=Point(
                        x=10,
                        y=20,
                        space=CoordinateSpace.LOGICAL_PIXELS,
                    )
                ),
                TerminationKind.SYSTEM_FAILURE,
                FailureDomain.RUNTIME,
                "action_coordinate_geometry_unavailable",
            ),
        )
        for action, termination_kind, failure_domain, failure_code in cases:
            with (
                self.subTest(action=action),
                tempfile.TemporaryDirectory() as directory,
            ):
                run_root, base_environment = self._fixture(
                    directory,
                    CountingExecutionEnvironment,
                )
                assert isinstance(base_environment, CountingExecutionEnvironment)

                trajectory = self._run(
                    run_root,
                    base_environment,
                    action_parser=FixedActionParser(action),
                )

                assert trajectory.termination is not None
                assert trajectory.termination.failure is not None
                self.assertEqual(base_environment.execute_calls, 0)
                self.assertIsNone(trajectory.steps[0].execution)
                self.assertEqual(
                    trajectory.termination.kind,
                    termination_kind,
                )
                self.assertEqual(
                    trajectory.termination.failure.domain,
                    failure_domain,
                )
                self.assertEqual(
                    trajectory.termination.failure.code,
                    failure_code,
                )
                self.assertTrue(
                    trajectory.termination.failure.details["reasons"]
                )
                self.assertTrue(validate_run(run_root).valid)

    def test_environment_port_failures_are_attributed_to_environment(self) -> None:
        cases = (
            (AcquireFailEnvironment, "environment_acquire_failed"),
            (ResetFailEnvironment, "environment_reset_failed"),
            (ObserveFailEnvironment, "observation_capture_failed"),
            (PreflightHealthFailEnvironment, "preflight_health_check_failed"),
        )
        for environment_type, expected_code in cases:
            with (
                self.subTest(environment=environment_type.__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                run_root, environment = self._fixture(directory, environment_type)
                trajectory = self._run(run_root, environment)

                assert trajectory.termination is not None
                assert trajectory.termination.failure is not None
                self.assertEqual(
                    trajectory.termination.failure.domain,
                    FailureDomain.ENVIRONMENT,
                )
                self.assertEqual(trajectory.termination.failure.code, expected_code)
                self.assertTrue(validate_run(run_root).valid)

    def test_observation_failure_does_not_reference_an_uncreated_step(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory, ObserveFailEnvironment)

            trajectory = self._run(run_root, environment)

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            self.assertEqual(trajectory.steps, [])
            self.assertIsNone(trajectory.termination.step_id)
            self.assertEqual(
                trajectory.termination.failure.details["attempted_step_id"],
                0,
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_policy_output_error_and_parser_bug_are_distinguished(self) -> None:
        cases = (
            (PolicyFailureParser(), TerminationKind.POLICY_FAILURE, FailureDomain.POLICY),
            (BuggyParser(), TerminationKind.SYSTEM_FAILURE, FailureDomain.PARSER),
        )
        for parser, termination_kind, failure_domain in cases:
            with (
                self.subTest(parser=type(parser).__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                run_root, environment = self._fixture(directory)
                trajectory = self._run(
                    run_root,
                    environment,
                    action_parser=parser,
                )

                assert trajectory.termination is not None
                assert trajectory.termination.failure is not None
                self.assertEqual(trajectory.termination.kind, termination_kind)
                self.assertEqual(
                    trajectory.termination.failure.domain,
                    failure_domain,
                )
                self.assertTrue(validate_run(run_root).valid)

    def test_executor_rejection_is_system_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory, RejectedEnvironment)

            trajectory = self._run(run_root, environment)

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            self.assertEqual(trajectory.termination.kind, TerminationKind.SYSTEM_FAILURE)
            self.assertEqual(trajectory.termination.failure.domain, FailureDomain.EXECUTOR)
            self.assertTrue(validate_run(run_root).valid)

    def test_partial_reward_does_not_become_success_or_sft(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory)

            trajectory = self._run(
                run_root,
                environment,
                verifier=PartialVerifier(),
            )

            assert trajectory.termination is not None
            assert trajectory.reward is not None
            assert trajectory.trainability is not None
            self.assertEqual(trajectory.reward.outcome, RewardOutcome.PARTIAL)
            self.assertNotEqual(trajectory.termination.kind, TerminationKind.SUCCESS)
            self.assertFalse(
                trajectory.trainability.for_purpose(TrainingPurpose.SFT).admitted
            )
            self.assertTrue(validate_run(run_root).valid)

    def test_release_failure_preserves_primary_success_and_blocks_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory, ReleaseFailEnvironment)

            trajectory = self._run(
                run_root,
                environment,
                verifier=SuccessVerifier(),
            )

            assert trajectory.termination is not None
            assert trajectory.trainability is not None
            self.assertEqual(trajectory.termination.kind, TerminationKind.SUCCESS)
            self.assertIn(
                "environment_release_failed",
                [incident.code for incident in trajectory.incidents],
            )
            self.assertFalse(trajectory.trainability.trainable)
            self.assertTrue(validate_run(run_root).valid)

    def test_final_health_degradation_is_recorded_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory, DegradedFinalEnvironment)

            trajectory = self._run(run_root, environment)

            assert trajectory.final_health is not None
            assert trajectory.health_summary is not None
            assert trajectory.termination is not None
            self.assertEqual(trajectory.final_health.status, HealthStatus.DEGRADED)
            self.assertFalse(trajectory.health_summary.all_required_checks_healthy)
            self.assertEqual(trajectory.termination.kind, TerminationKind.SYSTEM_FAILURE)
            self.assertTrue(validate_run(run_root).valid)

    def test_health_event_projection_divergence_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory)
            self._run(run_root, environment)
            events_path = run_root / "events.jsonl"
            events = [
                json.loads(line)
                for line in events_path.read_text(encoding="utf-8").splitlines()
            ]
            final_health = next(
                event
                for event in events
                if event["kind"] == "health_checked"
                and event["payload"]["phase"] == "final"
            )
            final_health["payload"]["report"]["status"] = "degraded"
            events_path.write_text(
                "".join(json.dumps(event) + "\n" for event in events),
                encoding="utf-8",
            )

            result = validate_run(run_root)

            self.assertFalse(result.valid)
            self.assertTrue(
                any("health_checked differs" in error for error in result.errors),
                result.errors,
            )

    def test_error_event_projection_divergence_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory, ReleaseFailEnvironment)
            self._run(run_root, environment, verifier=SuccessVerifier())
            events_path = run_root / "events.jsonl"
            events = [
                json.loads(line)
                for line in events_path.read_text(encoding="utf-8").splitlines()
            ]
            error_event = next(event for event in events if event["kind"] == "error")
            error_event["payload"]["message"] = "mutated incident"
            events_path.write_text(
                "".join(json.dumps(event) + "\n" for event in events),
                encoding="utf-8",
            )

            result = validate_run(run_root)

            self.assertFalse(result.valid)
            self.assertTrue(
                any("error events differ" in error for error in result.errors),
                result.errors,
            )

    def test_cancellation_finalizes_a_complete_trace_before_reraising(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, environment = self._fixture(directory)
            policy = CancellablePolicy()
            runner = EpisodeRunner(
                environment=environment,
                policy_backend=policy,
                prompt_builder=OpenCUAPromptBuilder(model="fake"),
                action_parser=OpenCUAActionParser(),
                verifier=OfflineVerifier(),
                max_steps=1,
            )

            async def cancel_during_generation() -> None:
                run_task = asyncio.create_task(
                    runner.run(
                        task=TaskSpec(task_id="task", instruction="click"),
                        policy=PolicySpec(policy_id="fake", model="fake"),
                        recorder=EventRecorder(run_root, "traj_cancelled"),
                    )
                )
                await policy.started.wait()
                run_task.cancel()
                await run_task

            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(cancel_during_generation())

            trajectory = CUATrajectory.model_validate_json(
                (run_root / "trajectories" / "traj_cancelled.json").read_text(
                    encoding="utf-8"
                )
            )
            assert trajectory.termination is not None
            self.assertEqual(trajectory.termination.kind, TerminationKind.CANCELLED)
            validation = validate_run(run_root)
            self.assertTrue(validation.valid, validation.errors)

    def test_cancellation_during_release_is_an_incident_and_trace_is_finalized(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root, base_environment = self._fixture(
                directory,
                CancellableReleaseEnvironment,
            )
            assert isinstance(base_environment, CancellableReleaseEnvironment)
            runner = EpisodeRunner(
                environment=base_environment,
                policy_backend=FakePolicy(),
                prompt_builder=OpenCUAPromptBuilder(model="fake"),
                action_parser=OpenCUAActionParser(),
                verifier=OfflineVerifier(),
                max_steps=1,
            )

            async def cancel_during_release() -> None:
                run_task = asyncio.create_task(
                    runner.run(
                        task=TaskSpec(task_id="task", instruction="click"),
                        policy=PolicySpec(policy_id="fake", model="fake"),
                        recorder=EventRecorder(run_root, "traj_release_cancelled"),
                    )
                )
                await base_environment.release_started.wait()
                run_task.cancel()
                await run_task

            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(cancel_during_release())

            trajectory = CUATrajectory.model_validate_json(
                (
                    run_root
                    / "trajectories"
                    / "traj_release_cancelled.json"
                ).read_text(encoding="utf-8")
            )
            self.assertIn(
                "environment_release_cancelled",
                [incident.code for incident in trajectory.incidents],
            )
            validation = validate_run(run_root)
            self.assertTrue(validation.valid, validation.errors)
