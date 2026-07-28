# CUARoll

CUARoll is a reliable, replayable, and observable trajectory runtime for
computer-use agent training and evaluation.

The project sits between computer-use environments such as OSWorld or CUA-Gym,
model servers such as vLLM, and reinforcement-learning frameworks such as veRL.
It does **not** implement an RL algorithm or a model-serving engine.

## Current milestone: v0.1 trace contract

The first release provides:

- versioned Pydantic models for CUA tasks, actions, observations, rewards,
  health evidence, events, and trajectories;
- append-only event recording and content-addressed artifact storage;
- a safe OpenCUA action parser without `eval`;
- an OpenAI-compatible remote policy client;
- a static screenshot environment for offline grounding experiments;
- a deterministic trainability gate;
- CLI commands for offline rollouts, trace validation, and JSON Schema export.

OSWorld, CUA-Gym, macOS execution, replay, and veRL integration are later
milestones. The action executor in v0.1 is dry-run only.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Run an offline grounding step

Start an OpenAI-compatible OpenCUA server on the remote GPU, then expose it
through a private network or SSH tunnel.

```bash
cuaroll offline \
  --image examples/offline_grounding/sample.png \
  --instruction "Click the browser address bar." \
  --base-url http://127.0.0.1:8000/v1 \
  --model opencua-7b \
  --output runs
```

The command records an append-only event stream and a finalized trajectory.
It never executes the predicted action.

## Validate a trace

```bash
cuaroll trace-validate runs/<run-id>
```

## Export contracts

```bash
cuaroll schema-export contracts
```

## Development

```bash
pytest
ruff check .
mypy src
```

See [docs/architecture.md](docs/architecture.md) for component boundaries and
[docs/failure-taxonomy.md](docs/failure-taxonomy.md) for trainability rules.
