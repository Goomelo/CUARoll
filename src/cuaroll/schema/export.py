"""JSON Schema contract export without CLI dependencies."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from cuaroll.schema.action import Action
from cuaroll.schema.event import EventEnvelope
from cuaroll.schema.trajectory import CUATrajectory


def export_contracts(output: Path) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    contracts = {
        "action.schema.json": TypeAdapter(Action).json_schema(),
        "trajectory.schema.json": CUATrajectory.model_json_schema(),
        "event.schema.json": EventEnvelope.model_json_schema(),
    }
    paths: list[Path] = []
    for filename, schema in contracts.items():
        path = output / filename
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(schema, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export CUARoll JSON Schema contracts")
    parser.add_argument("output", nargs="?", type=Path, default=Path("contracts"))
    arguments = parser.parse_args()
    exported = export_contracts(arguments.output)
    print(f"Exported {len(exported)} contracts to {arguments.output}")
