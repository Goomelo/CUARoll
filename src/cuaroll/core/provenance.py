"""Validation of the ordered visual evidence supplied to a policy."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from cuaroll.schema import (
    ArtifactManifest,
    Observation,
    PolicyImageRole,
    PolicyRequest,
    PolicyResponse,
    PolicySpec,
)


def policy_request_sha256(request: PolicyRequest) -> str:
    """Return a canonical digest that binds sampler evidence to one request."""

    payload = json.dumps(
        request.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def raw_text_sha256(raw_text: str) -> str:
    """Return the digest used to bind token evidence to persisted model text."""

    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def policy_generation_provenance_errors(
    *,
    policy: PolicySpec,
    request: PolicyRequest,
    response: PolicyResponse,
) -> list[str]:
    """Return strict RL provenance errors for one sampled policy response."""

    errors: list[str] = []
    if not policy.checkpoint:
        errors.append("policy_checkpoint_missing")
    if not policy.backend_version:
        errors.append("policy_backend_version_missing")
    if not policy.tokenizer_id:
        errors.append("policy_tokenizer_id_missing")
    if not policy.tokenizer_revision:
        errors.append("policy_tokenizer_revision_missing")

    provenance = response.generation_provenance
    if provenance is None:
        errors.append("generation_provenance_missing")
        return sorted(set(errors))

    if (
        policy.checkpoint is not None
        and provenance.policy_checkpoint != policy.checkpoint
    ):
        errors.append("generation_policy_checkpoint_mismatch")
    if provenance.backend != policy.backend:
        errors.append("generation_backend_mismatch")
    if (
        policy.backend_version is not None
        and provenance.backend_version != policy.backend_version
    ):
        errors.append("generation_backend_version_mismatch")
    if policy.tokenizer_id is not None and provenance.tokenizer_id != policy.tokenizer_id:
        errors.append("generation_tokenizer_id_mismatch")
    if (
        policy.tokenizer_revision is not None
        and provenance.tokenizer_revision != policy.tokenizer_revision
    ):
        errors.append("generation_tokenizer_revision_mismatch")
    if provenance.request_sha256 != policy_request_sha256(request):
        errors.append("generation_request_digest_mismatch")
    if provenance.raw_text_sha256 != raw_text_sha256(response.raw_text):
        errors.append("generation_raw_text_digest_mismatch")
    if (
        response.usage.completion_tokens is not None
        and response.usage.completion_tokens != len(provenance.sampled_tokens)
    ):
        errors.append("generation_completion_token_count_mismatch")
    return sorted(set(errors))


def policy_input_provenance_errors(
    request: PolicyRequest,
    *,
    current_observation: Observation,
    available_observations: Sequence[Observation],
    artifact_manifest: ArtifactManifest,
) -> list[str]:
    """Return deterministic reason codes for invalid policy image provenance.

    ``available_observations`` must contain only observations captured up to and
    including the current step. The order of ``request.image_inputs`` is the
    order sent to the model.
    """

    errors: list[str] = []
    observations_by_id = {
        observation.observation_id: observation
        for observation in available_observations
    }
    if len(observations_by_id) != len(available_observations):
        errors.append("available_observation_ids_not_unique")

    manifest_by_digest = {
        artifact.sha256: artifact for artifact in artifact_manifest.artifacts
    }
    if len(manifest_by_digest) != len(artifact_manifest.artifacts):
        errors.append("artifact_manifest_digests_not_unique")

    current_inputs = [
        image_input
        for image_input in request.image_inputs
        if image_input.role == PolicyImageRole.CURRENT
    ]
    if len(current_inputs) != 1:
        errors.append("current_image_count_invalid")
    else:
        current_input = current_inputs[0]
        if current_input.source_observation_id != current_observation.observation_id:
            errors.append("current_image_observation_mismatch")
        if current_input.artifact != current_observation.screenshot:
            errors.append("current_image_artifact_mismatch")

    sourced_observation_ids: list[str] = []
    for index, image_input in enumerate(request.image_inputs):
        artifact = image_input.artifact
        manifest_artifact = manifest_by_digest.get(artifact.sha256)
        if manifest_artifact is None:
            errors.append(f"image_{index}_artifact_untracked")
        elif manifest_artifact != artifact:
            errors.append(f"image_{index}_artifact_manifest_mismatch")

        source_id = image_input.source_observation_id
        if source_id is None:
            continue
        sourced_observation_ids.append(source_id)
        source_observation = observations_by_id.get(source_id)
        if source_observation is None:
            errors.append(f"image_{index}_source_observation_unknown")
            continue
        if source_observation.screenshot != artifact:
            errors.append(f"image_{index}_source_artifact_mismatch")
        if (
            image_input.role == PolicyImageRole.HISTORY
            and source_id == current_observation.observation_id
        ):
            errors.append(f"image_{index}_history_references_current_observation")

    if len(sourced_observation_ids) != len(set(sourced_observation_ids)):
        errors.append("source_observation_included_more_than_once")

    return sorted(set(errors))
