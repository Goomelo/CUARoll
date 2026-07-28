# Changelog

All notable changes are documented here.

## 0.1.0 - Unreleased

### Added

- Versioned task, action, observation, reward, health, event, and trajectory
  contracts.
- Crash-tolerant JSONL event recording and SHA-256 artifact storage.
- Secret redaction for persisted event payloads.
- Safe OpenCUA/PyAutoGUI-style action parsing without `eval`.
- OpenAI-compatible multimodal policy client.
- Dry-run static screenshot environment and offline verifier.
- Deterministic trainability gate separating policy and system failures.
- Offline rollout, trace validation, and schema export CLI commands.
- JSON Schema contracts, unit tests, type checks, linting, and GitHub CI.
