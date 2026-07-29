"""Recoverable event log, content-addressed artifacts, and projections."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from PIL import Image
from pydantic import BaseModel

from cuaroll.schema import (
    ArtifactIntegrityReport,
    ArtifactRef,
    CUATrajectory,
    EventEnvelope,
    EventKind,
    FailureDomain,
    FailureEvidence,
    HealthReport,
    HealthStatus,
    HealthSummary,
)
from cuaroll.trace.redaction import SecretRedactor


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        delete=False,
    ) as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


@contextmanager
def _exclusive_file_lock(path: Path) -> Iterator[None]:
    """Serialize recorder processes that share one run directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":  # pragma: no cover - exercised on Windows
            import msvcrt

            lock_api: Any = msvcrt
            lock_api.locking(handle.fileno(), lock_api.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                lock_api.locking(handle.fileno(), lock_api.LK_UNLCK, 1)
        else:  # pragma: no cover - exercised in Linux CI
            import fcntl

            lock_api = fcntl
            lock_api.flock(handle.fileno(), lock_api.LOCK_EX)
            try:
                yield
            finally:
                lock_api.flock(handle.fileno(), lock_api.LOCK_UN)


class LocalArtifactStore:
    """Content-addressed blobs rooted under one run directory."""

    _DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")

    def __init__(self, root: Path) -> None:
        self.root = root
        self.blob_root = root / "blobs" / "sha256"
        self.blob_root.mkdir(parents=True, exist_ok=True)

    def _path_for_digest(self, digest: str) -> Path:
        if self._DIGEST_PATTERN.fullmatch(digest) is None:
            raise ValueError("artifact digest must be 64 lowercase hexadecimal characters")
        root = self.blob_root.resolve()
        candidate = (root / digest[:2] / digest).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("artifact path escapes the content-addressed store")
        return candidate

    @staticmethod
    def _metadata_matches(artifact: ArtifactRef, content: bytes) -> bool:
        if len(content) != artifact.size_bytes:
            return False
        if not artifact.media_type.startswith("image/"):
            return artifact.width is None and artifact.height is None
        try:
            with Image.open(BytesIO(content)) as image:
                actual_width, actual_height = image.size
                actual_media_type = Image.MIME.get(image.format or "")
                image.verify()
        except Exception:
            return False
        if actual_media_type != artifact.media_type:
            return False
        if artifact.width is not None and artifact.width != actual_width:
            return False
        return artifact.height is None or artifact.height == actual_height

    def put_bytes(
        self,
        content: bytes,
        *,
        media_type: str,
        width: int | None = None,
        height: int | None = None,
        redacted: bool = False,
    ) -> ArtifactRef:
        digest = hashlib.sha256(content).hexdigest()
        artifact = ArtifactRef(
            sha256=digest,
            uri=f"sha256:{digest}",
            media_type=media_type,
            size_bytes=len(content),
            width=width,
            height=height,
            redacted=redacted,
        )
        if not self._metadata_matches(artifact, content):
            raise ValueError("artifact bytes do not match the declared metadata")
        destination = self._path_for_digest(digest)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
                temporary = Path(handle.name)
            os.replace(temporary, destination)
        return artifact

    def put_image(self, path: Path, *, redacted: bool = False) -> ArtifactRef:
        content = path.read_bytes()
        with Image.open(path) as image:
            width, height = image.size
            image_format = (image.format or path.suffix.removeprefix(".") or "png").lower()
        media_type = "image/jpeg" if image_format in {"jpg", "jpeg"} else f"image/{image_format}"
        return self.put_bytes(
            content,
            media_type=media_type,
            width=width,
            height=height,
            redacted=redacted,
        )

    def read_bytes(self, artifact: ArtifactRef) -> bytes:
        path = self._path_for_digest(artifact.sha256)
        content = path.read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != artifact.sha256:
            raise ValueError(f"Artifact digest mismatch: expected {artifact.sha256}, got {actual}")
        if not self._metadata_matches(artifact, content):
            raise ValueError(f"Artifact metadata mismatch for {artifact.sha256}")
        return content

    def exists(self, artifact: ArtifactRef) -> bool:
        return self._path_for_digest(artifact.sha256).is_file()

    def verify(self, artifacts: Sequence[ArtifactRef]) -> ArtifactIntegrityReport:
        missing: list[str] = []
        mismatched: list[str] = []
        for artifact in artifacts:
            path = self._path_for_digest(artifact.sha256)
            if not path.is_file():
                missing.append(artifact.sha256)
                continue
            content = path.read_bytes()
            actual = hashlib.sha256(content).hexdigest()
            if actual != artifact.sha256 or not self._metadata_matches(artifact, content):
                mismatched.append(artifact.sha256)
        return ArtifactIntegrityReport(
            verified=not missing and not mismatched,
            checked_artifacts=len(artifacts),
            missing=missing,
            mismatched=mismatched,
        )


def project_finalized_trajectory(
    events: Sequence[EventEnvelope],
    trajectory_id: str,
) -> CUATrajectory:
    """Build the materialized trajectory from the authoritative final event."""

    finalized = [
        event
        for event in events
        if event.trajectory_id == trajectory_id
        and event.kind == EventKind.TRAJECTORY_FINALIZED
    ]
    if len(finalized) != 1:
        raise ValueError(
            f"{trajectory_id}: expected one finalization event, found {len(finalized)}"
        )
    payload = finalized[0].payload.get("trajectory")
    if not isinstance(payload, dict):
        raise ValueError(f"{trajectory_id}: finalization event has no trajectory projection")
    return CUATrajectory.model_validate(payload)


class EventRecorder:
    """Append fsynced events and materialize trajectories from final events."""

    def __init__(
        self,
        run_root: Path,
        trajectory_id: str,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.run_root = run_root
        self.trajectory_id = trajectory_id
        self.events_path = run_root / "events.jsonl"
        self.lock_path = run_root / ".events.lock"
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._redactor = redactor or SecretRedactor()
        self._pending_recovery: FailureEvidence | None = None
        with self._lock, _exclusive_file_lock(self.lock_path):
            _, self._pending_recovery = self._recover_next_sequence()

    def _recover_next_sequence(self) -> tuple[int, FailureEvidence | None]:
        if not self.events_path.exists():
            return 0, None
        raw_lines = self.events_path.read_bytes().splitlines(keepends=True)
        valid_bytes: list[bytes] = []
        last_sequence = -1
        for index, raw_line in enumerate(raw_lines):
            if not raw_line.strip():
                valid_bytes.append(raw_line)
                continue
            try:
                event = EventEnvelope.model_validate_json(raw_line)
            except Exception as exc:
                if any(line.strip() for line in raw_lines[index + 1 :]):
                    raise ValueError(
                        f"event log corruption before tail at line {index + 1}"
                    ) from exc
                quarantine = (
                    self.run_root
                    / "quarantine"
                    / f"events-{time.time_ns()}.jsonl.part"
                )
                quarantine.parent.mkdir(parents=True, exist_ok=True)
                quarantine.write_bytes(b"".join(raw_lines[index:]))
                repaired = b"".join(valid_bytes)
                _atomic_write_text(
                    self.events_path,
                    repaired.decode("utf-8") if repaired else "",
                )
                return (
                    last_sequence + 1,
                    FailureEvidence(
                        domain=FailureDomain.RUNTIME,
                        code="event_log_tail_recovered",
                        message="Recovered an interrupted trailing JSON event",
                        retriable=False,
                        details={"quarantine": quarantine.relative_to(self.run_root).as_posix()},
                    ),
                )
            valid_bytes.append(raw_line if raw_line.endswith(b"\n") else raw_line + b"\n")
            if event.trajectory_id == self.trajectory_id:
                last_sequence = max(last_sequence, event.sequence)
        if raw_lines and not raw_lines[-1].endswith(b"\n"):
            _atomic_write_text(self.events_path, b"".join(valid_bytes).decode("utf-8"))
        return last_sequence + 1, None

    def _append_unlocked(
        self,
        kind: EventKind,
        payload: Any,
        sequence: int,
    ) -> EventEnvelope:
        event = EventEnvelope(
            sequence=sequence,
            trajectory_id=self.trajectory_id,
            kind=kind,
            payload=self._redactor.redact(_jsonable(payload or {})),
        )
        with self.events_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(event.model_dump_json() + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return event

    def record(self, kind: EventKind, payload: Any = None) -> EventEnvelope:
        with self._lock, _exclusive_file_lock(self.lock_path):
            sequence, recovery = self._recover_next_sequence()
            recovery = self._pending_recovery or recovery
            self._pending_recovery = None
            if recovery is not None and sequence == 0 and kind == EventKind.EPISODE_STARTED:
                event = self._append_unlocked(kind, payload, sequence)
                self._append_unlocked(EventKind.ERROR, recovery, sequence + 1)
                return event
            if recovery is not None:
                self._append_unlocked(EventKind.ERROR, recovery, sequence)
                sequence += 1
            return self._append_unlocked(kind, payload, sequence)

    def verify_artifacts(
        self,
        artifacts: Sequence[ArtifactRef],
    ) -> ArtifactIntegrityReport:
        return LocalArtifactStore(self.run_root).verify(artifacts)

    def finalize(self, trajectory: CUATrajectory) -> Path:
        """Persist the redacted event first, then its exact file projection."""

        if trajectory.termination is None:
            raise ValueError("cannot finalize a trajectory without termination")
        if trajectory.trainability is None:
            raise ValueError("cannot finalize a trajectory without admission decisions")
        if trajectory.finalized_at is None:
            raise ValueError("cannot finalize a trajectory without finalized_at")
        actual_integrity = self.verify_artifacts(
            trajectory.artifact_manifest.artifacts
        )
        if trajectory.artifact_integrity != actual_integrity:
            raise ValueError(
                "trajectory artifact integrity report does not match stored artifacts"
            )

        # Local import avoids a schema/trace/core import cycle during module load.
        from cuaroll.core.gate import decide_trainability

        recomputed = decide_trainability(trajectory)
        if recomputed != trajectory.trainability:
            raise ValueError("trajectory admission decisions do not match evidence")

        redacted = self._redactor.redact(_jsonable(trajectory))
        projected = CUATrajectory.model_validate(redacted)
        trajectory_path = (
            self.run_root / "trajectories" / f"{trajectory.trajectory_id}.json"
        )
        with self._lock, _exclusive_file_lock(self.lock_path):
            sequence, recovery = self._recover_next_sequence()
            recovery = self._pending_recovery or recovery
            self._pending_recovery = None
            if recovery is not None:
                self._append_unlocked(EventKind.ERROR, recovery, sequence)
                sequence += 1
            event = self._append_unlocked(
                EventKind.TRAJECTORY_FINALIZED,
                {"trajectory": projected},
                sequence,
            )
            materialized = CUATrajectory.model_validate(event.payload["trajectory"])
            _atomic_write_text(
                trajectory_path,
                materialized.model_dump_json(indent=2),
            )
        return trajectory_path


class TraceValidationResult(BaseModel):
    valid: bool
    event_count: int
    trajectory_count: int
    errors: list[str]


def _validate_lifecycle(
    trajectory_id: str,
    events: Sequence[EventEnvelope],
) -> list[str]:
    errors: list[str] = []
    kinds = [event.kind for event in events]
    if not kinds or kinds[0] != EventKind.EPISODE_STARTED:
        errors.append(f"{trajectory_id}: first event is not episode_started")
    required_once = (
        EventKind.EPISODE_STARTED,
        EventKind.EPISODE_TERMINATED,
        EventKind.TRAINABILITY_DECIDED,
        EventKind.TRAJECTORY_FINALIZED,
    )
    for kind in required_once:
        count = kinds.count(kind)
        if count != 1:
            errors.append(f"{trajectory_id}: expected one {kind.value}, found {count}")
    if EventKind.TRAJECTORY_FINALIZED in kinds and kinds[-1] != EventKind.TRAJECTORY_FINALIZED:
        errors.append(f"{trajectory_id}: events exist after trajectory_finalized")
    ordered = (
        EventKind.EPISODE_STARTED,
        EventKind.EPISODE_TERMINATED,
        EventKind.TRAINABILITY_DECIDED,
        EventKind.TRAJECTORY_FINALIZED,
    )
    positions = [kinds.index(kind) for kind in ordered if kind in kinds]
    if positions != sorted(positions):
        errors.append(f"{trajectory_id}: terminal lifecycle events are out of order")
    return errors


def _compare_step_events(
    trajectory: CUATrajectory,
    events: Sequence[EventEnvelope],
) -> list[str]:
    errors: list[str] = []
    mapping = {
        EventKind.OBSERVATION_CAPTURED: ("observation", "observation"),
        EventKind.POLICY_REQUESTED: ("request", "policy_request"),
        EventKind.POLICY_RESPONDED: ("response", "policy_response"),
        EventKind.ACTION_PARSED: ("action", "parsed_action"),
        EventKind.ACTION_EXECUTED: ("execution", "execution"),
    }
    for kind, (payload_key, attribute) in mapping.items():
        relevant = [
            event
            for event in events
            if event.kind == kind and isinstance(event.payload.get("step_id"), int)
        ]
        indexed = {
            event.payload["step_id"]: event.payload.get(payload_key)
            for event in relevant
        }
        step_ids = {step.step_id for step in trajectory.steps}
        event_step_ids = [event.payload["step_id"] for event in relevant]
        duplicates = sorted(
            step_id
            for step_id in set(event_step_ids)
            if event_step_ids.count(step_id) > 1
        )
        if duplicates:
            errors.append(
                f"{trajectory.trajectory_id}: duplicate {kind.value} events "
                f"for steps {duplicates}"
            )
        extras = sorted(set(event_step_ids) - step_ids)
        if extras:
            errors.append(
                f"{trajectory.trajectory_id}: orphan {kind.value} events "
                f"for steps {extras}"
            )
        for step in trajectory.steps:
            expected = getattr(step, attribute)
            actual = indexed.get(step.step_id)
            if expected is None and actual is None:
                continue
            if actual is None or _canonical(expected) != _canonical(actual):
                errors.append(
                    f"{trajectory.trajectory_id}: {kind.value} differs at step {step.step_id}"
                )
    return errors


def _expected_health_summary(trajectory: CUATrajectory) -> HealthSummary:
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
        report.status for report in reports if report.status != HealthStatus.HEALTHY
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


def _compare_health_events(
    trajectory: CUATrajectory,
    events: Sequence[EventEnvelope],
) -> list[str]:
    errors: list[str] = []
    expected: dict[tuple[str, int | None], HealthReport] = {}
    if trajectory.preflight_health is not None:
        expected[("preflight", None)] = trajectory.preflight_health
    if trajectory.final_health is not None:
        expected[("final", None)] = trajectory.final_health
    for step in trajectory.steps:
        expected[("before_action", step.step_id)] = step.health_before
        if step.health_after is not None:
            expected[("after_action", step.step_id)] = step.health_after

    actual: dict[tuple[str, int | None], HealthReport] = {}
    for event in events:
        if event.kind != EventKind.HEALTH_CHECKED:
            continue
        phase = event.payload.get("phase")
        step_id = event.payload.get("step_id")
        if not isinstance(phase, str) or (
            step_id is not None and not isinstance(step_id, int)
        ):
            errors.append(
                f"{trajectory.trajectory_id}: malformed health_checked event"
            )
            continue
        key = (phase, step_id)
        if key in actual:
            errors.append(
                f"{trajectory.trajectory_id}: duplicate health_checked event for {key}"
            )
            continue
        try:
            actual[key] = HealthReport.model_validate(event.payload.get("report"))
        except Exception as exc:
            errors.append(
                f"{trajectory.trajectory_id}: invalid health_checked event for {key}: {exc}"
            )

    for key in sorted(expected.keys() | actual.keys(), key=str):
        expected_report = expected.get(key)
        actual_report = actual.get(key)
        if expected_report is None:
            errors.append(
                f"{trajectory.trajectory_id}: orphan health_checked event for {key}"
            )
        elif actual_report is None:
            errors.append(
                f"{trajectory.trajectory_id}: missing health_checked event for {key}"
            )
        elif _canonical(expected_report) != _canonical(actual_report):
            errors.append(
                f"{trajectory.trajectory_id}: health_checked differs for {key}"
            )

    expected_summary = _expected_health_summary(trajectory)
    if trajectory.health_summary is None:
        if expected:
            errors.append(f"{trajectory.trajectory_id}: health summary is missing")
    elif _canonical(trajectory.health_summary) != _canonical(expected_summary):
        errors.append(
            f"{trajectory.trajectory_id}: health summary differs from health reports"
        )
    return errors


def _compare_error_events(
    trajectory: CUATrajectory,
    events: Sequence[EventEnvelope],
) -> list[str]:
    errors: list[str] = []
    event_incidents: list[FailureEvidence] = []
    for event in events:
        if event.kind != EventKind.ERROR:
            continue
        try:
            failure = FailureEvidence.model_validate(event.payload)
        except Exception as exc:
            errors.append(
                f"{trajectory.trajectory_id}: invalid error event payload: {exc}"
            )
            continue
        # Tail recovery is recorder-level evidence, not an episode outcome.
        if failure.code != "event_log_tail_recovered":
            event_incidents.append(failure)

    expected = Counter(_canonical(item) for item in trajectory.incidents)
    actual = Counter(_canonical(item) for item in event_incidents)
    if actual != expected:
        errors.append(
            f"{trajectory.trajectory_id}: error events differ from trajectory incidents"
        )
    return errors


def validate_run(run_root: Path) -> TraceValidationResult:
    errors: list[str] = []
    events_path = run_root / "events.jsonl"
    events: list[EventEnvelope] = []

    if not events_path.is_file():
        errors.append("events.jsonl is missing")
    else:
        for line_number, raw_line in enumerate(
            events_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not raw_line.strip():
                continue
            try:
                events.append(EventEnvelope.model_validate_json(raw_line))
            except Exception as exc:
                errors.append(f"events.jsonl:{line_number}: {exc}")

    by_trajectory: dict[str, list[EventEnvelope]] = {}
    for event in events:
        by_trajectory.setdefault(event.trajectory_id, []).append(event)
    for trajectory_id, trajectory_events in by_trajectory.items():
        sequences = [event.sequence for event in trajectory_events]
        expected = list(range(len(sequences)))
        if sequences != expected:
            errors.append(f"{trajectory_id}: non-contiguous event sequence {sequences}")
        errors.extend(_validate_lifecycle(trajectory_id, trajectory_events))

    trajectory_by_id: dict[str, CUATrajectory] = {}
    trajectory_root = run_root / "trajectories"
    if trajectory_root.is_dir():
        for path in sorted(trajectory_root.glob("*.json")):
            try:
                trajectory = CUATrajectory.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
                trajectory_by_id[trajectory.trajectory_id] = trajectory
                store = LocalArtifactStore(run_root)
                integrity = store.verify(trajectory.artifact_manifest.artifacts)
                if not integrity.verified:
                    errors.append(
                        f"{trajectory.trajectory_id}: artifact integrity failure "
                        f"missing={integrity.missing} mismatched={integrity.mismatched}"
                    )
                if trajectory.artifact_integrity is None:
                    errors.append(
                        f"{trajectory.trajectory_id}: artifact integrity report is missing"
                    )
                elif _canonical(trajectory.artifact_integrity) != _canonical(integrity):
                    errors.append(
                        f"{trajectory.trajectory_id}: artifact integrity report "
                        "differs from rehash result"
                    )
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
    else:
        errors.append("trajectories directory is missing")

    for trajectory_id, trajectory_events in by_trajectory.items():
        if trajectory_id not in trajectory_by_id:
            errors.append(f"{trajectory_id}: events have no materialized trajectory")
            continue
        try:
            projected = project_finalized_trajectory(trajectory_events, trajectory_id)
        except Exception as exc:
            errors.append(str(exc))
            continue
        materialized = trajectory_by_id[trajectory_id]
        if _canonical(projected) != _canonical(materialized):
            errors.append(f"{trajectory_id}: event projection differs from trajectory file")
        errors.extend(_compare_step_events(materialized, trajectory_events))
        errors.extend(_compare_health_events(materialized, trajectory_events))
        errors.extend(_compare_error_events(materialized, trajectory_events))

        if materialized.trainability is not None:
            # Local import avoids a schema/trace/core import cycle during module load.
            from cuaroll.core.gate import decide_trainability

            recomputed = decide_trainability(materialized)
            if _canonical(recomputed) != _canonical(materialized.trainability):
                errors.append(
                    f"{trajectory_id}: trainability differs from recomputed evidence"
                )

        started = next(
            (event for event in trajectory_events if event.kind == EventKind.EPISODE_STARTED),
            None,
        )
        if started is not None:
            if _canonical(started.payload.get("task")) != _canonical(materialized.task):
                errors.append(f"{trajectory_id}: task differs from episode_started")
            if _canonical(started.payload.get("policy")) != _canonical(materialized.policy):
                errors.append(f"{trajectory_id}: policy differs from episode_started")

        terminal = next(
            (
                event
                for event in trajectory_events
                if event.kind == EventKind.EPISODE_TERMINATED
            ),
            None,
        )
        if terminal is not None and _canonical(terminal.payload.get("termination")) != _canonical(
            materialized.termination
        ):
            errors.append(f"{trajectory_id}: termination differs from terminal event")

        admission = next(
            (
                event
                for event in trajectory_events
                if event.kind == EventKind.TRAINABILITY_DECIDED
            ),
            None,
        )
        if admission is not None and _canonical(
            admission.payload.get("decision")
        ) != _canonical(materialized.trainability):
            errors.append(f"{trajectory_id}: trainability differs from admission event")

        verifier_events = [
            event
            for event in trajectory_events
            if event.kind == EventKind.VERIFIER_RAN
        ]
        if len(verifier_events) > 1:
            errors.append(f"{trajectory_id}: expected at most one verifier_ran event")
        if verifier_events and _canonical(
            verifier_events[0].payload.get("reward")
        ) != _canonical(materialized.reward):
            errors.append(f"{trajectory_id}: reward differs from verifier event")
        if materialized.reward is not None and not verifier_events:
            errors.append(f"{trajectory_id}: trajectory reward has no verifier event")

    for trajectory_id in trajectory_by_id.keys() - by_trajectory.keys():
        errors.append(f"{trajectory_id}: trajectory file has no events")

    return TraceValidationResult(
        valid=not errors,
        event_count=len(events),
        trajectory_count=len(trajectory_by_id),
        errors=errors,
    )
