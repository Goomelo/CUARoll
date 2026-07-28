# Failure taxonomy

| Domain | Examples | Default training treatment |
|---|---|---|
| `policy` | invalid action, premature finish, wrong click | keep for preference/RL if verifier is valid |
| `environment` | reset failure, VM crash, stale image | reject |
| `executor` | event injection failure, coordinate transform failure | reject |
| `model_service` | HTTP timeout, server crash | reject and retry |
| `parser` | runtime parser bug or unsupported configured format | reject until audited |
| `verifier` | exception, missing state, inconsistent output | reject |
| `runtime` | unexpected orchestrator exception | reject |

Each classification must include evidence. The taxonomy is not a replacement
for the original exception or system logs.

## Gate invariant

```text
trainable
= policy participated
AND environment remained healthy
AND execution path is valid
AND verifier execution is valid
AND no system failure occurred
```

The v0.1 gate is deterministic and intentionally conservative.
