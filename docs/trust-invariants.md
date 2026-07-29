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
- each admission decision contains exactly one result for every purpose.

## Admission invariants

For any training purpose, the gate verifies:

1. interaction steps are contiguous and non-empty;
2. every observation artifact is tracked and rehashed;
3. every ordered policy image is tracked, matches its source observation, and
   includes the current observation exactly once;
4. every request has a response with the same request ID;
5. every response yields a typed action;
6. every action has accepted, live execution evidence;
7. preflight, before-action, after-action, and final health are all `HEALTHY`;
8. the verifier ran successfully;
9. reward outcome and termination agree;
10. no environment, executor, model-service, parser, verifier, or runtime
   incident occurred.

The analysis purpose is retained even when these checks fail. It is excluded
from the `trainable` property.

Request identity is also checked before parsing or execution. A stale response
is a model-service failure and cannot produce a desktop side effect; the gate
repeats the check as defense in depth.

Policy image provenance is checked before the model backend is called. An
invalid current-image or source-observation link is a runtime failure and
cannot consume model inference or cause a desktop side effect.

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
