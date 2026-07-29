# Trust invariants

CUARoll v0.1-alpha treats a trajectory as evidence, not as a label supplied by
the caller. A `SUCCESS` string or positive score cannot make an otherwise empty
record trainable.

## Construction invariants

- rejected execution requires failure evidence;
- accepted execution cannot carry failure evidence;
- accepted live execution requires at least one executed event;
- invalid verifier execution requires verifier failure evidence;
- invalid verifier execution cannot assert a score or outcome;
- artifact digests are lowercase SHA-256 values and must agree with their URI;
- observation screenshots and policy image inputs are sized image artifacts;
- a non-null termination step ID references an existing interaction step;
- a `HEALTHY` report cannot contain failing probe evidence;
- actions reject non-finite numbers and bound waits, durations, and scrolls;
- model-pixel actions use exclusive screenshot bounds and normalized actions
  remain within the closed interval `[0, 1]`;
- each admission decision contains exactly one result for every purpose.

## Admission invariants

For any training purpose, the gate verifies:

1. interaction steps are contiguous and non-empty;
2. every observation artifact is tracked and rehashed;
3. every ordered policy image is tracked, matches its source observation, and
   includes the current observation exactly once;
4. every request has a response with the same request ID;
5. every response yields a typed action;
6. every pointer action is valid for the exact observation used to choose it;
7. every action has accepted, live execution evidence;
8. preflight, before-action, after-action, and final health are all `HEALTHY`;
9. the verifier ran successfully;
10. reward outcome and termination agree;
11. no environment, executor, model-service, parser, verifier, or runtime
   incident occurred.

The analysis purpose is retained even when these checks fail. It is excluded
from the `trainable` property.

Request identity is also checked before parsing or execution. A stale response
is a model-service failure and cannot produce a desktop side effect; the gate
repeats the check as defense in depth.

Policy image provenance is checked before the model backend is called. An
invalid current-image or source-observation link is a runtime failure and
cannot consume model inference or cause a desktop side effect.
The request model must also equal the trajectory's declared policy model; a
prompt-builder mismatch is rejected before inference.

Action coordinates are checked after parsing and before execution. The v0.1
port can prove bounds only for `normalized` and `model_pixels`. It rejects
`logical_pixels` and `physical_pixels` until a future environment contract can
provide and attest target-display geometry.

Offline- and online-RL admissions additionally require native sampler evidence
for every step. The evidence binds sampled token IDs and log probabilities to
the declared policy checkpoint, backend version, tokenizer revision, canonical
policy-request digest, and raw-response digest. A generic API response without
this evidence is not an RL trajectory.

`online_rl` admission means the recorded rollout is a self-consistent candidate
from its declared behavior policy. A trainer must still compare that immutable
checkpoint identity with its current rollout policy when the sample is
consumed; a trace cannot prove future policy freshness by itself.

Native generation provenance is optional for non-RL traces, but it is never
ignored when present. An asserted checkpoint, tokenizer, request, response, or
token-count mismatch makes the evidence inconsistent and blocks every training
purpose. The runner performs this validation before action parsing or execution
so inconsistent native evidence cannot produce a desktop side effect.

## Failure attribution

`PolicyOutputError` marks a recognized case where model output cannot be
converted into a supported action. Unexpected parser exceptions use the
`parser` domain and are system failures. This prevents parser bugs from being
learned as negative policy examples.

## Persistence invariants

- event sequence numbers are contiguous per trajectory;
- terminal lifecycle events occur exactly once and in order;
- no event follows `trajectory_finalized`;
- the full redacted final event is the source of the trajectory JSON;
- granular step, reward, termination, and admission events match that
  projection;
- granular health and error events match projected health and incidents;
- health summaries are derived consistently from their reports;
- referenced artifacts are rehashed and checked for size, media type, and
  raster dimensions where applicable;
- event-only and trajectory-only orphans are rejected;
- an interrupted final JSONL fragment is quarantined and reported;
- a valid final JSON object missing its newline is repaired before append;
- process-level locking serializes writers sharing a run directory.

`event_log_tail_recovered` is recorder-level repair evidence and is deliberately
excluded from episode incidents; it remains visible as an `ERROR` event.

These invariants establish an auditable alpha contract. They do not yet provide
environment state replay or guarantee production reliability.
