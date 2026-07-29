"""Verifier for observations that have no executable ground truth."""

from __future__ import annotations

from typing import Any

from cuaroll.schema import RewardOutcome, RewardResult, TaskSpec


class OfflineVerifier:
    async def evaluate(self, task: TaskSpec, handle: Any) -> RewardResult:
        del task, handle
        return RewardResult(
            execution_valid=True,
            score=None,
            outcome=RewardOutcome.UNKNOWN,
            components={"mode": "offline_grounding", "has_ground_truth": False},
            verifier_id="offline-noop",
            verifier_version="0.1",
        )
