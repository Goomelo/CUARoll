"""Framework-agnostic ports used by the CUARoll runtime."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from cuaroll.schema import (
    Action,
    EnvironmentSpec,
    ExecutionResult,
    HealthReport,
    Observation,
    PolicyRequest,
    PolicyResponse,
    RewardResult,
    StepTrace,
    TaskSpec,
)

EnvironmentHandle = Any


class EnvironmentAdapter(Protocol):
    @property
    def spec(self) -> EnvironmentSpec: ...

    async def acquire(self, task: TaskSpec) -> EnvironmentHandle: ...

    async def reset(self, handle: EnvironmentHandle, task: TaskSpec) -> dict[str, Any]: ...

    async def observe(self, handle: EnvironmentHandle) -> Observation: ...

    async def execute(
        self, handle: EnvironmentHandle, action: Action
    ) -> ExecutionResult: ...

    async def health(self, handle: EnvironmentHandle) -> HealthReport: ...

    async def release(self, handle: EnvironmentHandle) -> None: ...


class PolicyBackend(Protocol):
    async def generate(self, request: PolicyRequest) -> PolicyResponse: ...


class PromptBuilder(Protocol):
    def build(
        self,
        task: TaskSpec,
        observation: Observation,
        history: Sequence[StepTrace],
    ) -> PolicyRequest: ...


class ActionParser(Protocol):
    def parse(self, response: PolicyResponse, observation: Observation) -> Action: ...


class Verifier(Protocol):
    async def evaluate(
        self,
        task: TaskSpec,
        handle: EnvironmentHandle,
    ) -> RewardResult: ...
