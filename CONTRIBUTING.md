# Contributing

1. Keep the core independent of OSWorld, CUA-Gym, model servers, and RL
   trainers.
2. Add or update golden fixtures for every action parser change.
3. Preserve raw failure evidence; do not collapse exceptions into reward zero.
4. Update JSON Schema contracts for intentional schema changes.
5. Run:

```bash
pytest
ruff check .
mypy src
```

Live-environment tests must be opt-in and must not require secrets in CI.
