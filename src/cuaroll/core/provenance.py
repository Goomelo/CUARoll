"""Validation of the ordered visual evidence supplied to a policy."""

from __future__ import annotations

from collections.abc import Sequence

from cuaroll.schema import (
    ArtifactManifest,
    Observation,
    PolicyImageRole,
    PolicyRequest,
)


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
