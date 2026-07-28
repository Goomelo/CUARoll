"""Dry-run environment backed by one immutable screenshot."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cuaroll.schema import (
    Action,
    EnvironmentSpec,
    ExecutionResult,
    FailureDomain,
    FailureEvidence,
    HealthEvidence,
    HealthReport,
    HealthStatus,
    Observation,
    TaskSpec,
)
from cuaroll.trace import LocalArtifactStore


@dataclass(frozen=True)
class StaticHandle:
    image_path: Path


class StaticScreenshotEnvironment:
    """Offline environment that records but never executes model actions."""

    def __init__(self, image_path: Path, artifact_store: LocalArtifactStore) -> None:
        self.image_path = image_path
        self.artifact_store = artifact_store
        self._spec = EnvironmentSpec(
            environment_id="static-screenshot",
            adapter="static",
            platform="offline",
            version="0.1",
            metadata={"dry_run": True},
        )

    @property
    def spec(self) -> EnvironmentSpec:
        return self._spec

    async def acquire(self, task: TaskSpec) -> StaticHandle:
        del task
        return StaticHandle(image_path=self.image_path)

    async def reset(self, handle: StaticHandle, task: TaskSpec) -> dict[str, Any]:
        del task
        if not handle.image_path.is_file():
            raise FileNotFoundError(handle.image_path)
        return {"image_path": str(handle.image_path), "immutable": True}

    async def observe(self, handle: StaticHandle) -> Observation:
        artifact = self.artifact_store.put_image(handle.image_path)
        return Observation(
            screenshot=artifact,
            structured_state={"mode": "offline", "immutable": True},
            environment_state_hash=artifact.sha256,
        )

    async def execute(self, handle: StaticHandle, action: Action) -> ExecutionResult:
        del handle
        started = time.perf_counter()
        return ExecutionResult(
            accepted=True,
            dry_run=True,
            executed_events=[{"would_execute": action.model_dump(mode="json")}],
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def health(self, handle: StaticHandle) -> HealthReport:
        exists = handle.image_path.is_file()
        return HealthReport(
            status=HealthStatus.HEALTHY if exists else HealthStatus.UNHEALTHY,
            evidence=[
                HealthEvidence(
                    probe="static_image_exists",
                    ok=exists,
                    message=None if exists else f"Missing image: {handle.image_path}",
                )
            ],
        )

    async def release(self, handle: StaticHandle) -> None:
        del handle

    @staticmethod
    def missing_image_failure(path: Path) -> FailureEvidence:
        return FailureEvidence(
            domain=FailureDomain.ENVIRONMENT,
            code="static_image_missing",
            message=f"Static image is missing: {path}",
            retriable=False,
        )
