"""CUARoll command-line interface."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated

import typer

from cuaroll.adapters.env import StaticScreenshotEnvironment
from cuaroll.adapters.models.opencua import OpenCUAActionParser, OpenCUAPromptBuilder
from cuaroll.adapters.policy import OpenAICompatiblePolicy
from cuaroll.adapters.verifier import OfflineVerifier
from cuaroll.core import EpisodeRunner
from cuaroll.schema import (
    CUATrajectory,
    PolicySpec,
    TaskSpec,
)
from cuaroll.schema.export import export_contracts
from cuaroll.schema.trajectory import new_id
from cuaroll.trace import EventRecorder, LocalArtifactStore, validate_run

app = typer.Typer(
    name="cuaroll",
    help="Evidence-aware trajectories for computer-use agents.",
    no_args_is_help=True,
)


async def _offline_run(
    *,
    image: Path,
    instruction: str,
    base_url: str,
    model: str,
    output: Path,
    api_key: str | None,
) -> CUATrajectory:
    run_id = new_id("run")
    run_root = output / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    store = LocalArtifactStore(run_root)
    environment = StaticScreenshotEnvironment(image, store)
    backend = OpenAICompatiblePolicy(
        base_url=base_url,
        artifact_store=store,
        api_key=api_key,
    )
    prompt_builder = OpenCUAPromptBuilder(model=model)
    parser = OpenCUAActionParser()
    runner = EpisodeRunner(
        environment=environment,
        policy_backend=backend,
        prompt_builder=prompt_builder,
        action_parser=parser,
        verifier=OfflineVerifier(),
        max_steps=1,
    )
    task = TaskSpec(
        task_id=new_id("task"),
        instruction=instruction,
        source="cli",
        metadata={"image_name": image.name},
    )
    policy = PolicySpec(
        policy_id=model,
        model=model,
        backend="openai-compatible",
        prompt_version=prompt_builder.version,
        parser_version=parser.version,
        sampling={"temperature": 0.0},
    )
    recorder = EventRecorder(run_root, new_id("traj"))
    trajectory = await runner.run(task=task, policy=policy, recorder=recorder)
    (run_root / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "mode": "offline",
                "trajectory_id": trajectory.trajectory_id,
                "base_url": base_url,
                "model": model,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return trajectory


@app.command()
def offline(
    image: Annotated[
        Path,
        typer.Option(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    instruction: Annotated[str, typer.Option(help="Natural-language task.")],
    base_url: Annotated[
        str,
        typer.Option(help="OpenAI-compatible base URL ending in /v1."),
    ] = "http://127.0.0.1:8000/v1",
    model: Annotated[str, typer.Option()] = "opencua-7b",
    output: Annotated[Path, typer.Option(file_okay=False)] = Path("runs"),
    api_key_env: Annotated[
        str,
        typer.Option(help="Environment variable containing the API key."),
    ] = "OPENAI_API_KEY",
) -> None:
    """Predict one action from a screenshot and record a dry-run trajectory."""

    trajectory = asyncio.run(
        _offline_run(
            image=image,
            instruction=instruction,
            base_url=base_url,
            model=model,
            output=output,
            api_key=os.getenv(api_key_env),
        )
    )
    action = trajectory.steps[-1].parsed_action if trajectory.steps else None
    typer.echo(
        json.dumps(
            {
                "trajectory_id": trajectory.trajectory_id,
                "termination": (
                    trajectory.termination.model_dump(mode="json")
                    if trajectory.termination
                    else None
                ),
                "action": action.model_dump(mode="json") if action else None,
                "trainable": bool(
                    trajectory.trainability and trajectory.trainability.trainable
                ),
            },
            indent=2,
        )
    )


@app.command("trace-validate")
def trace_validate(
    run_root: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, dir_okay=True, readable=True),
    ],
) -> None:
    """Validate lifecycle, projections, admission evidence, and artifacts."""

    result = validate_run(run_root)
    typer.echo(result.model_dump_json(indent=2))
    if not result.valid:
        raise typer.Exit(code=1)


@app.command("schema-export")
def schema_export(
    output: Annotated[Path, typer.Argument(file_okay=False)] = Path("contracts"),
) -> None:
    """Export versioned JSON Schema contracts."""

    output.mkdir(parents=True, exist_ok=True)
    contracts = export_contracts(output)
    typer.echo(f"Exported {len(contracts)} contracts to {output}")


if __name__ == "__main__":
    app()
