# Trajectory format

The root `CUATrajectory` contains:

- schema, configuration, policy, environment, and task provenance;
- ordered `StepTrace` objects;
- raw policy responses and parsed typed actions;
- optional native sampled-token evidence bound to the behavior policy and
  canonical request/response digests;
- ordered policy image inputs, each carrying an artifact reference, semantic
  role, and source observation ID where applicable;
- coordinate-space metadata;
- verifier validity, explicit outcome, optional threshold, and score;
- primary termination separately from secondary incidents;
- preflight, per-step, final, and summarized health evidence;
- a purpose-specific admission decision;
- content-addressed artifact references.

## Important semantic distinctions

`RewardResult(execution_valid=False, score=None, outcome=UNKNOWN)` means the
verifier did not produce a trustworthy result. It must include verifier failure
evidence and must not be converted to zero reward.

`RewardOutcome.PARTIAL` is not task success, even when its score is positive.
Only an explicit `SUCCESS` outcome may produce a success termination.

`TerminationKind.SYSTEM_FAILURE` means infrastructure invalidated the episode.
It must not be used as a negative policy sample.

`TerminationKind.POLICY_FAILURE` means the environment remained trustworthy but
the policy produced an invalid or unsuccessful behavior. Such trajectories may
be useful for preference or RL training, but not automatically for SFT.

`incidents` preserves later or secondary failures such as environment release
errors without replacing the primary task termination. Any non-policy incident
still blocks all training purposes.

`ExecutionResult(accepted=True, dry_run=False)` must contain executed-event
evidence. A rejected execution must contain failure evidence. Dry-run
executions are analysis-only.

Every observation screenshot must be a sized image artifact. A policy request
contains an ordered `image_inputs` sequence rather than an uncorrelated list of
digests. Exactly one input must have the `current` role, and its observation ID
and artifact metadata must match the current `StepTrace`. Historical inputs
must point to observations already captured by that trajectory, while auxiliary
inputs remain explicitly labeled.

Pointer actions are validated against that same current observation before
execution and again at admission. Model-pixel bounds are
`0 <= x < width, 0 <= y < height`; normalized coordinates use `[0, 1]`.
Logical and physical coordinates require target-display geometry, which is not
part of the v0.1 environment port, so they are rejected before execution.

`PolicyResponse.generation_provenance` is optional because many remote APIs do
not expose original token IDs, log probabilities, and immutable serving
identity. When present, it must come from the native sampler and bind:

- policy checkpoint and serving backend version;
- tokenizer ID and revision;
- the canonical `PolicyRequest` SHA-256;
- the raw response text SHA-256;
- each sampled token ID and its log probability.

When `completion_tokens` is reported, its count must match the native sampled
token evidence.

Missing provenance does not invalidate a trace for analysis, SFT, or preference
use. It does reject both RL purposes. Online-RL consumers must additionally
re-check that the recorded behavior checkpoint is still their current policy.

When `Termination.step_id` is present, it references a materialized
`StepTrace`. Failures that occur while attempting to capture a new observation
use `step_id=null` and may preserve the attempted index in failure details.

The materialized JSON is derived from the redacted `trajectory_finalized`
event. `trace-validate` checks that lifecycle, step, reward, termination,
admission, artifacts, event projection, and materialized JSON agree.

Run `cuaroll schema-export contracts` after an intentional schema change. CI
checks that committed contracts match the Python models.
