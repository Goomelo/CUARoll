# CUARoll

CUARoll is an evidence-aware trajectory contract and admission prototype for
computer-use agent training and evaluation.

The project sits between computer-use environments such as OSWorld or CUA-Gym,
model servers such as vLLM, and reinforcement-learning frameworks such as veRL.
It does **not** implement an RL algorithm or a model-serving engine.

## Current milestone: v0.1-alpha trusted trace contract

The alpha release provides:

- versioned Pydantic models for CUA tasks, actions, observations, rewards,
  health evidence, events, and trajectories;
- purpose-specific admission decisions for analysis, SFT, preference, offline
  RL, and online RL;
- explicit success, partial, failure, and unknown reward outcomes;
- append-only event recording, truncated-tail recovery, process locking, and
  content-addressed artifact storage;
- artifact rehashing and consistency checks between lifecycle events, step
  events, the final event projection, and the materialized trajectory;
- ordered model-image provenance linking every current or historical image to
  the observation and content-addressed artifact actually sent to the policy;
- observation-relative coordinate validation that rejects out-of-bounds or
  unverifiable pointer actions before an executor can receive them;
- native generation-provenance contracts that bind RL candidates to an exact
  checkpoint, backend, tokenizer, request, response text, token IDs, and token
  log probabilities;
- distinct policy-output and parser-runtime failure attribution;
- preflight, per-step, and final environment health evidence;
- primary termination outcomes that are not overwritten by cleanup incidents;
- a safe OpenCUA action parser without `eval`;
- an OpenAI-compatible remote policy client;
- a static screenshot environment for offline grounding experiments;
- CLI commands for offline rollouts, trace validation, and JSON Schema export.

OSWorld, CUA-Gym, macOS execution, replay, and veRL integration are later
milestones. The action executor in v0.1 is dry-run only.

The current offline command therefore produces analysis evidence, not
interactive SFT or RL data. CUARoll does not yet claim full environment replay,
distributed rollout scheduling, or production reliability.

The generic OpenAI-compatible client deliberately leaves native generation
provenance unset: a chat-completions response without original sampled token
IDs and their log probabilities can support analysis, SFT, or preference
workflows, but cannot pass the offline- or online-RL admission rules.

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

The command records an append-only event stream and a redacted final
trajectory projection. It never executes the predicted action, so every
training purpose is rejected while the analysis purpose remains available.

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

See [docs/architecture.md](docs/architecture.md) for component boundaries,
[docs/trust-invariants.md](docs/trust-invariants.md) for the evidence contract,
[docs/failure-taxonomy.md](docs/failure-taxonomy.md) for admission rules, and
[docs/versioning.md](docs/versioning.md) for package and schema compatibility.
