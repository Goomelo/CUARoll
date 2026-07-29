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

## Event-backed persistence

Each lifecycle transition is appended to `events.jsonl` and fsynced before the
runner advances. Large artifacts are stored by SHA-256.

In v0.1-alpha, the authoritative terminal event contains a redacted complete
trajectory snapshot. The materialized trajectory JSON is generated from that
event, and validation cross-checks it against granular lifecycle and step
events. This removes the former two independent writes, but it is not yet a
general replay engine or a projector that reconstructs every field solely from
granular events.

The recorder also:

- fsyncs appended events;
- atomically replaces materialized trajectories;
- quarantines one interrupted trailing JSON event and records recovery
  evidence;
- serializes writers with a process-level file lock;
- recalculates artifact hashes during validation.

## Known alpha persistence limits

`events.jsonl` is one run-level file. Sequence recovery currently scans that
file while holding the run lock, so repeated appends approach quadratic work
and unrelated trajectories contend on the same lock. This is acceptable for
the deterministic alpha workload, not for concurrent OSWorld rollout. Before
that milestone, persistence should move to per-trajectory logs plus a run
index, or to SQLite WAL.

Validation reports a missing materialized trajectory even when an authoritative
final event exists; automatic rematerialization is not implemented yet. Both
changes require explicit storage-format and recovery semantics and are kept out
of this invariant-hardening patch.

## v0.1 safety boundary

The static screenshot adapter never executes an action. It records
`would_execute` evidence. Live macOS, OSWorld, and CUA-Gym adapters are separate
milestones and must implement their own health checks and safety policies.

Before any adapter receives a pointer action, the core validates normalized or
model-pixel coordinates against the current observation. Target logical and
physical pixels remain disabled until the environment port exposes attested
display geometry; the runtime does not guess a DPI or transform.

Consequently, static trajectories are admissible for analysis only.
