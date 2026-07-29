# Versioning

CUARoll separates the Python package version from the persisted contract
version.

- The package currently uses `0.1.0a1`, a PEP 440 alpha release.
- `CUATrajectory.schema_version` remains `0.1.0` while the first contract family
  is under alpha development.
- Committed JSON Schemas are generated from the Python models and checked in
  CI.

Before a stable `0.1.0` package release, unreleased alpha snapshots may require
migration when a field is renamed or strengthened. After the stable release,
an incompatible persisted-contract change must increment `schema_version` and
ship an explicit migration or compatibility reader.

The package version changes for implementation, documentation, and adapter
releases even when the persisted schema is unchanged. Once the contract leaves
alpha, the schema version changes whenever persisted meaning or shape changes.
