from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from cuaroll.adapters.env import StaticScreenshotEnvironment
from cuaroll.adapters.models.opencua import OpenCUAActionParser, OpenCUAPromptBuilder
from cuaroll.adapters.verifier import OfflineVerifier
from cuaroll.core import EpisodeRunner
from cuaroll.schema import (
    Click,
    FailureDomain,
    PolicyRequest,
    PolicyResponse,
    PolicySpec,
    TaskSpec,
    TerminationKind,
)
from cuaroll.trace import EventRecorder, LocalArtifactStore, validate_run


class FakePolicy:
    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        return PolicyResponse(
            request_id=request.request_id,
            raw_text="Action: click(10, 20)",
            latency_ms=2,
        )


class FailingPolicy:
    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        del request
        raise TimeoutError("model server timed out")


class RunnerTests(unittest.TestCase):
    def test_offline_runner_produces_complete_valid_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            image_path = tmp_path / "screen.png"
            Image.new("RGB", (100, 80), color="white").save(image_path)
            run_root = tmp_path / "run"
            store = LocalArtifactStore(run_root)
            environment = StaticScreenshotEnvironment(image_path, store)
            runner = EpisodeRunner(
                environment=environment,
                policy_backend=FakePolicy(),
                prompt_builder=OpenCUAPromptBuilder(model="fake"),
                action_parser=OpenCUAActionParser(),
                verifier=OfflineVerifier(),
                max_steps=1,
            )
            recorder = EventRecorder(run_root, "traj_test")

            trajectory = asyncio.run(
                runner.run(
                    task=TaskSpec(task_id="task", instruction="click"),
                    policy=PolicySpec(policy_id="fake", model="fake"),
                    recorder=recorder,
                )
            )

            self.assertEqual(len(trajectory.steps), 1)
            self.assertIsInstance(trajectory.steps[0].parsed_action, Click)
            self.assertIsNotNone(trajectory.trainability)
            assert trajectory.trainability is not None
            self.assertFalse(trajectory.trainability.trainable)
            result = validate_run(run_root)
            self.assertTrue(result.valid, result.errors)

    def test_model_service_failure_is_not_trainable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            image_path = tmp_path / "screen.png"
            Image.new("RGB", (100, 80), color="white").save(image_path)
            run_root = tmp_path / "run"
            store = LocalArtifactStore(run_root)
            environment = StaticScreenshotEnvironment(image_path, store)
            runner = EpisodeRunner(
                environment=environment,
                policy_backend=FailingPolicy(),
                prompt_builder=OpenCUAPromptBuilder(model="fake"),
                action_parser=OpenCUAActionParser(),
                verifier=OfflineVerifier(),
                max_steps=1,
            )

            trajectory = asyncio.run(
                runner.run(
                    task=TaskSpec(task_id="task", instruction="click"),
                    policy=PolicySpec(policy_id="fake", model="fake"),
                    recorder=EventRecorder(run_root, "traj_failure"),
                )
            )

            assert trajectory.termination is not None
            assert trajectory.termination.failure is not None
            assert trajectory.trainability is not None
            self.assertEqual(
                trajectory.termination.kind,
                TerminationKind.SYSTEM_FAILURE,
            )
            self.assertEqual(
                trajectory.termination.failure.domain,
                FailureDomain.MODEL_SERVICE,
            )
            self.assertFalse(trajectory.trainability.trainable)
            self.assertTrue(validate_run(run_root).valid)
