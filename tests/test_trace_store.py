import json
import multiprocessing
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from cuaroll.core import decide_trainability
from cuaroll.schema import (
    ArtifactIntegrityReport,
    ArtifactManifest,
    ArtifactRef,
    CUATrajectory,
    EnvironmentSpec,
    EventEnvelope,
    EventKind,
    FailureDomain,
    FailureEvidence,
    PolicySpec,
    TaskSpec,
    Termination,
    TerminationKind,
)
from cuaroll.trace import (
    EventRecorder,
    LocalArtifactStore,
    project_finalized_trajectory,
    validate_run,
)


def _record_concurrently(
    root: str,
    trajectory_id: str,
    worker_id: int,
    count: int,
    ready: Any,
    start: Any,
) -> None:
    recorder = EventRecorder(Path(root), trajectory_id)
    ready.put(worker_id)
    start.wait(timeout=10)
    for item in range(count):
        recorder.record(
            EventKind.ERROR,
            FailureEvidence(
                domain=FailureDomain.RUNTIME,
                code=f"concurrent_writer_{worker_id}_{item}",
                message="synthetic concurrent writer incident",
                details={"worker_id": worker_id, "item": item},
            ),
        )


def finalize_minimal_trace(
    root: Path,
    *,
    trajectory_id: str = "traj_test",
    instruction: str = "test",
) -> CUATrajectory:
    store = LocalArtifactStore(root)
    artifact = store.put_bytes(b"image", media_type="application/octet-stream")
    task = TaskSpec(task_id="task", instruction=instruction)
    policy = PolicySpec(policy_id="policy", model="model")
    recorder = EventRecorder(root, trajectory_id)
    recorder.record(EventKind.EPISODE_STARTED, {"task": task, "policy": policy})
    trajectory = CUATrajectory(
        trajectory_id=trajectory_id,
        task=task,
        environment=EnvironmentSpec(
            environment_id="env",
            adapter="test",
            platform="test",
        ),
        policy=policy,
        termination=Termination(
            kind=TerminationKind.COMPLETED,
            reason="test",
        ),
        finalized_at=datetime.now(timezone.utc),
        artifact_manifest=ArtifactManifest(artifacts=[artifact]),
        artifact_integrity=ArtifactIntegrityReport(
            verified=True,
            checked_artifacts=1,
        ),
    )
    trajectory.trainability = decide_trainability(trajectory)
    recorder.record(
        EventKind.EPISODE_TERMINATED,
        {"termination": trajectory.termination},
    )
    recorder.record(
        EventKind.TRAINABILITY_DECIDED,
        {"decision": trajectory.trainability},
    )
    recorder.finalize(trajectory)
    return trajectory


class TraceStoreTests(unittest.TestCase):
    def test_artifact_reference_rejects_traversal_and_uri_mismatch(self) -> None:
        with self.assertRaises(ValidationError):
            ArtifactRef(
                sha256="../../../../secret",
                uri="anything",
                media_type="image/png",
                size_bytes=1,
            )
        with self.assertRaises(ValidationError):
            ArtifactRef(
                sha256="a" * 64,
                uri=f"sha256:{'b' * 64}",
                media_type="image/png",
                size_bytes=1,
            )

        with tempfile.TemporaryDirectory() as directory:
            store = LocalArtifactStore(Path(directory))
            with self.assertRaisesRegex(ValueError, "64 lowercase hexadecimal"):
                store._path_for_digest("../../../../secret")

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

    def test_artifact_size_and_image_metadata_are_verified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            store = LocalArtifactStore(tmp_path)
            with self.assertRaisesRegex(ValueError, "declared metadata"):
                store.put_bytes(b"not-an-image", media_type="image/png")
            binary = store.put_bytes(
                b"payload",
                media_type="application/octet-stream",
            )
            wrong_size = binary.model_copy(update={"size_bytes": binary.size_bytes + 1})
            self.assertFalse(store.verify([wrong_size]).verified)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                store.read_bytes(wrong_size)

            image_path = tmp_path / "screen.png"
            Image.new("RGB", (10, 8), color="white").save(image_path)
            image = store.put_image(image_path)
            wrong_dimensions = image.model_copy(update={"width": 11})
            wrong_media_type = image.model_copy(update={"media_type": "image/jpeg"})
            self.assertFalse(store.verify([wrong_dimensions]).verified)
            self.assertFalse(store.verify([wrong_media_type]).verified)

    def test_finalized_trace_is_projected_from_authoritative_event(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            expected = finalize_minimal_trace(tmp_path)

            result = validate_run(tmp_path)
            events = [
                json.loads(line)
                for line in (tmp_path / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            projected = project_finalized_trajectory(
                [EventEnvelope.model_validate(event) for event in events],
                expected.trajectory_id,
            )

            self.assertTrue(result.valid, result.errors)
            self.assertEqual(result.event_count, 4)
            self.assertEqual(result.trajectory_count, 1)
            self.assertEqual(projected, expected)

    def test_finalized_trajectory_is_redacted_with_same_policy_as_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            finalize_minimal_trace(
                tmp_path,
                instruction="Authorization: Bearer top.secret.token",
            )

            events_text = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
            trajectory_text = (
                tmp_path / "trajectories" / "traj_test.json"
            ).read_text(encoding="utf-8")

            self.assertNotIn("top.secret.token", events_text)
            self.assertNotIn("top.secret.token", trajectory_text)
            self.assertIn("[REDACTED]", events_text)
            self.assertIn("[REDACTED]", trajectory_text)
            self.assertTrue(validate_run(tmp_path).valid)

    def test_truncated_tail_is_quarantined_and_recovery_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            task = TaskSpec(task_id="task", instruction="test")
            policy = PolicySpec(policy_id="policy", model="model")
            recorder = EventRecorder(tmp_path, "traj_test")
            recorder.record(EventKind.EPISODE_STARTED, {"task": task, "policy": policy})
            with (tmp_path / "events.jsonl").open("ab") as handle:
                handle.write(b'{"truncated":')

            recovered = EventRecorder(tmp_path, "traj_test")
            trajectory = CUATrajectory(
                trajectory_id="traj_test",
                task=task,
                environment=EnvironmentSpec(
                    environment_id="env",
                    adapter="test",
                    platform="test",
                ),
                policy=policy,
                termination=Termination(
                    kind=TerminationKind.COMPLETED,
                    reason="recovered",
                ),
                finalized_at=datetime.now(timezone.utc),
                artifact_integrity=ArtifactIntegrityReport(
                    verified=True,
                    checked_artifacts=0,
                ),
            )
            trajectory.trainability = decide_trainability(trajectory)
            recovered.record(
                EventKind.EPISODE_TERMINATED,
                {"termination": trajectory.termination},
            )
            recovered.record(
                EventKind.TRAINABILITY_DECIDED,
                {"decision": trajectory.trainability},
            )
            recovered.finalize(trajectory)

            self.assertEqual(
                len(list((tmp_path / "quarantine").glob("*.part"))),
                1,
            )
            self.assertIn(
                "event_log_tail_recovered",
                (tmp_path / "events.jsonl").read_text(encoding="utf-8"),
            )
            self.assertTrue(validate_run(tmp_path).valid)

    def test_valid_json_tail_without_newline_is_repaired_before_append(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            recorder = EventRecorder(tmp_path, "traj_test")
            recorder.record(
                EventKind.ERROR,
                FailureEvidence(
                    domain=FailureDomain.RUNTIME,
                    code="first",
                    message="first event",
                ),
            )
            events_path = tmp_path / "events.jsonl"
            events_path.write_bytes(events_path.read_bytes().rstrip(b"\n"))

            recorder.record(
                EventKind.ERROR,
                FailureEvidence(
                    domain=FailureDomain.RUNTIME,
                    code="second",
                    message="second event",
                ),
            )

            raw = events_path.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            events = [
                EventEnvelope.model_validate_json(line)
                for line in raw.splitlines()
                if line
            ]
            self.assertEqual([event.sequence for event in events], [0, 1])

    def test_artifact_tampering_is_detected_by_rehashing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            trajectory = finalize_minimal_trace(tmp_path)
            artifact = trajectory.artifact_manifest.artifacts[0]
            blob_path = (
                tmp_path
                / "blobs"
                / "sha256"
                / artifact.sha256[:2]
                / artifact.sha256
            )
            blob_path.write_bytes(b"tampered")

            result = validate_run(tmp_path)

            self.assertFalse(result.valid)
            self.assertTrue(
                any("artifact integrity failure" in error for error in result.errors)
            )

    def test_event_and_materialized_trajectory_divergence_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            finalize_minimal_trace(tmp_path)
            trajectory_path = tmp_path / "trajectories" / "traj_test.json"
            payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
            payload["task"]["instruction"] = "diverged"
            trajectory_path.write_text(json.dumps(payload), encoding="utf-8")

            result = validate_run(tmp_path)

            self.assertFalse(result.valid)
            self.assertTrue(
                any("event projection differs" in error for error in result.errors)
            )

    def test_finalize_rejects_stale_admission_decision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            task = TaskSpec(task_id="task", instruction="test")
            policy = PolicySpec(policy_id="policy", model="model")
            recorder = EventRecorder(tmp_path, "traj_test")
            recorder.record(EventKind.EPISODE_STARTED, {"task": task, "policy": policy})
            trajectory = CUATrajectory(
                trajectory_id="traj_test",
                task=task,
                environment=EnvironmentSpec(
                    environment_id="env",
                    adapter="test",
                    platform="test",
                ),
                policy=policy,
                termination=Termination(
                    kind=TerminationKind.COMPLETED,
                    reason="initial",
                ),
                finalized_at=datetime.now(timezone.utc),
                artifact_integrity=ArtifactIntegrityReport(
                    verified=True,
                    checked_artifacts=0,
                ),
            )
            trajectory.trainability = decide_trainability(trajectory)
            trajectory.termination = Termination(
                kind=TerminationKind.SUCCESS,
                reason="mutated after admission",
            )

            with self.assertRaisesRegex(ValueError, "admission decisions"):
                recorder.finalize(trajectory)

    def test_multiple_processes_allocate_contiguous_sequences(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            task = TaskSpec(task_id="task", instruction="test")
            policy = PolicySpec(policy_id="policy", model="model")
            recorder = EventRecorder(tmp_path, "traj_test")
            recorder.record(EventKind.EPISODE_STARTED, {"task": task, "policy": policy})
            context = multiprocessing.get_context("spawn")
            ready = context.Queue()
            start = context.Event()
            processes = [
                context.Process(
                    target=_record_concurrently,
                    args=(directory, "traj_test", worker_id, 3, ready, start),
                )
                for worker_id in range(2)
            ]
            for process in processes:
                process.start()
            for _ in processes:
                ready.get(timeout=10)
            start.set()
            for process in processes:
                process.join(timeout=20)
                self.assertEqual(process.exitcode, 0)

            trajectory = CUATrajectory(
                trajectory_id="traj_test",
                task=task,
                environment=EnvironmentSpec(
                    environment_id="env",
                    adapter="test",
                    platform="test",
                ),
                policy=policy,
                termination=Termination(
                    kind=TerminationKind.COMPLETED,
                    reason="test",
                ),
                finalized_at=datetime.now(timezone.utc),
                artifact_integrity=ArtifactIntegrityReport(
                    verified=True,
                    checked_artifacts=0,
                ),
            )
            trajectory.incidents = [
                FailureEvidence.model_validate(event["payload"])
                for event in (
                    json.loads(line)
                    for line in (tmp_path / "events.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                if event["kind"] == EventKind.ERROR.value
            ]
            trajectory.trainability = decide_trainability(trajectory)
            recorder.record(
                EventKind.EPISODE_TERMINATED,
                {"termination": trajectory.termination},
            )
            recorder.record(
                EventKind.TRAINABILITY_DECIDED,
                {"decision": trajectory.trainability},
            )
            recorder.finalize(trajectory)

            sequences = [
                json.loads(line)["sequence"]
                for line in (tmp_path / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(sequences, list(range(len(sequences))))
            self.assertTrue(validate_run(tmp_path).valid)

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
