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
- each admission decision contains exactly one result for every purpose.

## Admission invariants

For any training purpose, the gate verifies:

1. interaction steps are contiguous and non-empty;
2. every observation artifact is tracked and rehashed;
3. every request has a response with the same request ID;
4. every response yields a typed action;
5. every action has accepted, live execution evidence;
6. preflight, before-action, after-action, and final health are all `HEALTHY`;
7. the verifier ran successfully;
8. reward outcome and termination agree;
9. no environment, executor, model-service, parser, verifier, or runtime
   incident occurred.

The analysis purpose is retained even when these checks fail. It is excluded
from the `trainable` property.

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
- referenced artifacts are rehashed from disk;
- event-only and trajectory-only orphans are rejected;
- an interrupted final JSONL fragment is quarantined and reported;
- process-level locking serializes writers sharing a run directory.

These invariants establish an auditable alpha contract. They do not yet provide
environment state replay or guarantee production reliability.
