# Changelog

All notable changes are documented here.

## 0.1.0a1 - Unreleased

### Added

- Versioned task, action, observation, reward, health, event, and trajectory
  contracts.
- Recoverable JSONL tail handling, cross-process recording locks, atomic
  materialization, and SHA-256 artifact storage.
- Secret redaction for persisted event payloads.
- Safe OpenCUA/PyAutoGUI-style action parsing without `eval`.
- OpenAI-compatible multimodal policy client.
- Dry-run static screenshot environment and offline verifier.
- Explicit reward outcomes and purpose-specific trajectory admission.
- Evidence checks covering real execution, request/response identity, health,
  artifacts, verifier validity, and outcome consistency.
- Separate policy-output and parser-runtime failure attribution.
- Primary termination outcomes plus non-overwriting secondary incidents.
- Preflight, per-step, final, and summarized environment health.
- Event-to-trajectory projection and semantic trace validation.
- Pre-execution request/response identity checks that prevent stale model
  responses from causing desktop side effects.
- Strict artifact-reference validation, contained content-addressed paths, and
  size/image metadata verification.
- Health/error event projection checks and missing-final-newline recovery.
- Environment-port failure attribution and finite, bounded action numerics.
- Ordered policy-image provenance with pre-inference rejection of untracked,
  mismatched, duplicated, or unknown observation inputs.
- Sized-image constraints for observations and policy inputs, plus referential
  integrity for termination step IDs.
- Observation-relative coordinate checks that prevent out-of-bounds or
  unverifiable pointer actions from reaching an executor.
- Native sampled-token provenance bound to exact policy, tokenizer, request,
  and response identities for offline- and online-RL admission.
- Offline rollout, trace validation, and schema export CLI commands.
- JSON Schema contracts, unit tests, type checks, linting, and GitHub CI.

### Changed

- Replaced `PolicyRequest.image_refs` with ordered, observation-linked
  `image_inputs`; earlier unreleased trace snapshots are not compatibility
  targets.
- Replaced unbound response `logprobs` with a typed native generation-provenance
  contract; generic API responses no longer qualify as RL trajectories.
- Replaced the ambiguous `trainable + purposes` decision with one admission
  result and reason set per purpose.
- Restricted dry-run static screenshot trajectories to analysis.
- Replaced `score > 0` success inference with verifier-declared outcomes.
- Shifted tests from happy paths toward invariant and fault injection coverage.
