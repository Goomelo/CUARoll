"""Crash-tolerant local event and artifact storage."""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from PIL import Image
from pydantic import BaseModel

from cuaroll.schema import ArtifactRef, CUATrajectory, EventEnvelope, EventKind
from cuaroll.trace.redaction import SecretRedactor


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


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


class LocalArtifactStore:
    """Content-addressed blobs rooted under one run directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.blob_root = root / "blobs" / "sha256"
        self.blob_root.mkdir(parents=True, exist_ok=True)

    def _path_for_digest(self, digest: str) -> Path:
        return self.blob_root / digest[:2] / digest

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
        destination = self._path_for_digest(digest)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
                temporary = Path(handle.name)
            os.replace(temporary, destination)
        return ArtifactRef(
            sha256=digest,
            uri=f"sha256:{digest}",
            media_type=media_type,
            size_bytes=len(content),
            width=width,
            height=height,
            redacted=redacted,
        )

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
        return content

    def exists(self, artifact: ArtifactRef) -> bool:
        return self._path_for_digest(artifact.sha256).is_file()


class EventRecorder:
    """Append and fsync one JSON event per line."""

    def __init__(
        self,
        run_root: Path,
        trajectory_id: str,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.run_root = run_root
        self.trajectory_id = trajectory_id
        self.events_path = run_root / "events.jsonl"
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sequence = self._recover_next_sequence()
        self._redactor = redactor or SecretRedactor()

    def _recover_next_sequence(self) -> int:
        if not self.events_path.exists():
            return 0
        last = -1
        for raw_line in self.events_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            event = EventEnvelope.model_validate_json(raw_line)
            if event.trajectory_id == self.trajectory_id:
                last = max(last, event.sequence)
        return last + 1

    def record(self, kind: EventKind, payload: Any = None) -> EventEnvelope:
        with self._lock:
            event = EventEnvelope(
                sequence=self._sequence,
                trajectory_id=self.trajectory_id,
                kind=kind,
                payload=self._redactor.redact(_jsonable(payload or {})),
            )
            with self.events_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(event.model_dump_json() + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._sequence += 1
            return event

    def finalize(self, trajectory: CUATrajectory) -> Path:
        trajectory_path = (
            self.run_root / "trajectories" / f"{trajectory.trajectory_id}.json"
        )
        _atomic_write_text(
            trajectory_path,
            trajectory.model_dump_json(indent=2),
        )
        self.record(
            EventKind.TRAJECTORY_FINALIZED,
            {"trajectory_path": trajectory_path.relative_to(self.run_root).as_posix()},
        )
        return trajectory_path


class TraceValidationResult(BaseModel):
    valid: bool
    event_count: int
    trajectory_count: int
    errors: list[str]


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

    trajectories: list[CUATrajectory] = []
    trajectory_root = run_root / "trajectories"
    if trajectory_root.is_dir():
        for path in sorted(trajectory_root.glob("*.json")):
            try:
                trajectory = CUATrajectory.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
                trajectories.append(trajectory)
                for artifact in trajectory.artifact_manifest.artifacts:
                    blob_path = (
                        run_root
                        / "blobs"
                        / "sha256"
                        / artifact.sha256[:2]
                        / artifact.sha256
                    )
                    if not blob_path.is_file():
                        errors.append(
                            f"{trajectory.trajectory_id}: missing artifact {artifact.sha256}"
                        )
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
    else:
        errors.append("trajectories directory is missing")

    finalized_ids = {
        event.trajectory_id
        for event in events
        if event.kind == EventKind.TRAJECTORY_FINALIZED
    }
    for trajectory in trajectories:
        if trajectory.trajectory_id not in finalized_ids:
            errors.append(f"{trajectory.trajectory_id}: finalization event is missing")

    return TraceValidationResult(
        valid=not errors,
        event_count=len(events),
        trajectory_count=len(trajectories),
        errors=errors,
    )
