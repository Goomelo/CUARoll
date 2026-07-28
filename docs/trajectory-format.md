# Trajectory format

The root `CUATrajectory` contains:

- schema, configuration, policy, environment, and task provenance;
- ordered `StepTrace` objects;
- raw policy responses and parsed typed actions;
- coordinate-space metadata;
- verifier validity separately from verifier score;
- system health and termination evidence;
- a deterministic trainability decision;
- content-addressed artifact references.

## Important semantic distinctions

`RewardResult(execution_valid=False, score=None)` means the verifier did not
produce a trustworthy result. It must not be converted to zero reward.

`TerminationKind.SYSTEM_FAILURE` means infrastructure invalidated the episode.
It must not be used as a negative policy sample.

`TerminationKind.POLICY_FAILURE` means the environment remained trustworthy but
the policy produced an invalid or unsuccessful behavior. Such trajectories may
be useful for preference or RL training, but not automatically for SFT.

Run `cuaroll schema-export contracts` after an intentional schema change. CI
checks that committed contracts match the Python models.
