# Architecture

CUARoll owns the environment-to-training boundary. It does not own model
serving, RL algorithms, desktop VM images, or benchmark task definitions.

```text
OSWorld / CUA-Gym / static screenshots
                 |
        EnvironmentAdapter
                 |
          EpisodeRunner
          /     |      \
   Policy   TraceStore   Verifier
     |          |           |
vLLM/API   events+blobs   evidence
                 |
         TrainabilityGate
                 |
       SFT / veRL / analysis
```

## Stable core

`cuaroll.schema` defines versioned data contracts. `cuaroll.core` depends only
on these contracts and Protocol interfaces. Adapters are optional and can be
replaced without changing a trajectory's meaning.

## Event-first persistence

Each lifecycle transition is appended to `events.jsonl` and fsynced before the
runner advances. Large artifacts are stored by SHA-256. A finalized trajectory
is an indexed projection over those events and artifacts.

This design preserves evidence when a model request, process, or environment
fails before normal task completion.

## v0.1 safety boundary

The static screenshot adapter never executes an action. It records
`would_execute` evidence. Live macOS, OSWorld, and CUA-Gym adapters are separate
milestones and must implement their own health checks and safety policies.
