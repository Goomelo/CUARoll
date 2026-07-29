"""OpenCUA-oriented prompt construction."""

from __future__ import annotations

from collections.abc import Sequence

from cuaroll.schema import (
    Observation,
    PolicyImageInput,
    PolicyImageRole,
    PolicyRequest,
    StepTrace,
    TaskSpec,
)

DEFAULT_SYSTEM_PROMPT = """You are a computer-use agent.
Inspect the screenshot and return exactly one next action.
Use a PyAutoGUI-style call such as click(x, y), write("text"), hotkey("ctrl", "l"),
scroll(delta), wait(seconds), or finish(). Do not return executable code beyond the action."""


class OpenCUAPromptBuilder:
    version = "opencua-v1"

    def __init__(
        self,
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    def build(
        self,
        task: TaskSpec,
        observation: Observation,
        history: Sequence[StepTrace],
    ) -> PolicyRequest:
        recent_actions = [
            step.parsed_action.model_dump(mode="json")
            for step in history[-3:]
            if step.parsed_action is not None
        ]
        width = observation.screenshot.width
        height = observation.screenshot.height
        prompt = (
            f"Task: {task.instruction}\n"
            f"Screenshot size: {width}x{height} pixels.\n"
            f"Recent actions: {recent_actions or 'none'}\n"
            "Return the single best next action."
        )
        return PolicyRequest(
            model=self.model,
            system_prompt=self.system_prompt,
            user_prompt=prompt,
            image_inputs=[
                PolicyImageInput(
                    artifact=observation.screenshot,
                    role=PolicyImageRole.CURRENT,
                    source_observation_id=observation.observation_id,
                )
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            metadata={"prompt_version": self.version},
        )
