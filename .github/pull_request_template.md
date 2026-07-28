## What changed

<!-- Summarize the implementation and its public behavior. -->

## Why

<!-- Explain the CUA runtime or trajectory-quality problem being addressed. -->

## Validation

- [ ] `ruff check .`
- [ ] `mypy src`
- [ ] `pytest`
- [ ] Generated contracts match `contracts/`

## Trace and safety impact

- [ ] No secrets or production traces are included.
- [ ] System failures are not converted to policy reward zero.
- [ ] Intentional schema changes include regenerated contracts.
