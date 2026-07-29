# Failure taxonomy

| Domain | Examples | Default training treatment |
|---|---|---|
| `policy` | invalid action, premature finish, wrong click | invalid action is analysis-only in v0.1; executed failures may be admitted by purpose |
| `environment` | reset failure, VM crash, stale image | reject |
| `executor` | event injection failure, coordinate transform failure | reject |
| `model_service` | HTTP timeout, server crash | reject and retry |
| `parser` | runtime parser bug or unsupported configured format | reject until audited |
| `verifier` | exception, missing state, inconsistent output | reject |
| `runtime` | unexpected orchestrator exception | reject |

Each classification must include evidence. The taxonomy is not a replacement
for the original exception or system logs.

## Shared training-evidence invariant

```text
training admissible
= at least one interaction step
AND policy request and matching response exist
AND a typed action exists
AND environment remained healthy
AND execution was accepted and was not a dry-run
AND executed-event evidence exists
AND all referenced artifacts pass content rehashing
AND verifier execution is valid
AND termination and reward outcome agree
AND no system failure occurred
```

`UNKNOWN` and `DEGRADED` health are not healthy. A parser implementation
exception is a system incident; only an explicitly recognized policy-output
parse error is a policy failure.

## Purpose-specific admission

| Purpose | Additional rule |
|---|---|
| `analysis` | Always retained, including system failures; never makes `trainable=True` |
| `sft` | Explicit success termination and explicit verifier success outcome |
| `preference` | Comparable score and explicit non-unknown outcome |
| `offline_rl` | Preference evidence plus policy checkpoint and response log probabilities |
| `online_rl` | Comparable score and explicit non-unknown outcome |

Valid policy failures with complete live execution evidence may be useful for
preference or online RL. Missing actions, missing executions, dry-runs, or
system incidents remain analysis-only. In particular, an invalid action output
has no typed action or execution evidence and is therefore analysis-only in
v0.1-alpha.

The v0.1-alpha gate is deterministic and intentionally conservative. It
produces one admission result with reasons for every purpose.
