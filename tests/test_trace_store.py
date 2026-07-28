import json
import tempfile
import unittest
from pathlib import Path

from cuaroll.schema import (
    ArtifactManifest,
    CUATrajectory,
    EnvironmentSpec,
    EventKind,
    PolicySpec,
    TaskSpec,
    Termination,
    TerminationKind,
)
from cuaroll.trace import EventRecorder, LocalArtifactStore, validate_run


class TraceStoreTests(unittest.TestCase):
    def test_content_addressing_deduplicates_blobs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            store = LocalArtifactStore(tmp_path)
            first = store.put_bytes(b"same", media_type="application/octet-stream")
            second = store.put_bytes(b"same", media_type="application/octet-stream")

            self.assertEqual(first.sha256, second.sha256)
            self.assertEqual(store.read_bytes(first), b"same")
            self.assertEqual(
                len(list((tmp_path / "blobs" / "sha256").rglob(first.sha256))),
                1,
            )

    def test_finalized_trace_validates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            store = LocalArtifactStore(tmp_path)
            artifact = store.put_bytes(b"image", media_type="image/png")
            recorder = EventRecorder(tmp_path, "traj_test")
            recorder.record(EventKind.EPISODE_STARTED, {"test": True})
            trajectory = CUATrajectory(
                trajectory_id="traj_test",
                task=TaskSpec(task_id="task", instruction="test"),
                environment=EnvironmentSpec(
                    environment_id="env",
                    adapter="test",
                    platform="test",
                ),
                policy=PolicySpec(policy_id="policy", model="model"),
                termination=Termination(
                    kind=TerminationKind.COMPLETED,
                    reason="test",
                ),
                artifact_manifest=ArtifactManifest(artifacts=[artifact]),
            )
            recorder.finalize(trajectory)

            result = validate_run(tmp_path)

            self.assertTrue(result.valid, result.errors)
            self.assertEqual(result.event_count, 2)
            self.assertEqual(result.trajectory_count, 1)

    def test_event_recorder_redacts_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            recorder = EventRecorder(tmp_path, "traj_test")
            recorder.record(
                EventKind.ERROR,
                {
                    "api_key": "sk-abcdefgh12345678",
                    "message": "Authorization: Bearer top.secret.token",
                    "total_tokens": 42,
                },
            )

            payload = json.loads(
                (tmp_path / "events.jsonl").read_text(encoding="utf-8")
            )["payload"]
            self.assertEqual(payload["api_key"], "[REDACTED]")
            self.assertNotIn("top.secret.token", payload["message"])
            self.assertEqual(payload["total_tokens"], 42)
