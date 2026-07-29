import unittest

from cuaroll.core.provenance import (
    policy_input_provenance_errors,
    policy_request_sha256,
)
from cuaroll.schema import (
    ArtifactManifest,
    ArtifactRef,
    Observation,
    PolicyImageInput,
    PolicyImageRole,
    PolicyRequest,
)


def image_artifact(digest_character: str) -> ArtifactRef:
    digest = digest_character * 64
    return ArtifactRef(
        sha256=digest,
        uri=f"sha256:{digest}",
        media_type="image/png",
        size_bytes=1,
        width=100,
        height=80,
    )


class PolicyInputProvenanceTests(unittest.TestCase):
    def test_policy_request_digest_is_canonical_and_content_sensitive(self) -> None:
        current = Observation(
            observation_id="obs_current",
            screenshot=image_artifact("a"),
        )
        image_input = PolicyImageInput(
            artifact=current.screenshot,
            role=PolicyImageRole.CURRENT,
            source_observation_id=current.observation_id,
        )
        first = PolicyRequest(
            request_id="req_fixed",
            model="model",
            user_prompt="act",
            image_inputs=[image_input],
            metadata={"b": 2, "a": 1},
        )
        second = PolicyRequest(
            request_id="req_fixed",
            model="model",
            user_prompt="act",
            image_inputs=[image_input],
            metadata={"a": 1, "b": 2},
        )

        self.assertEqual(
            policy_request_sha256(first),
            policy_request_sha256(second),
        )
        second.user_prompt = "different"
        self.assertNotEqual(
            policy_request_sha256(first),
            policy_request_sha256(second),
        )

    def test_ordered_history_and_current_images_are_accepted(self) -> None:
        history = Observation(
            observation_id="obs_history",
            screenshot=image_artifact("a"),
        )
        current = Observation(
            observation_id="obs_current",
            screenshot=image_artifact("b"),
        )
        request = PolicyRequest(
            model="model",
            user_prompt="act",
            image_inputs=[
                PolicyImageInput(
                    artifact=history.screenshot,
                    role=PolicyImageRole.HISTORY,
                    source_observation_id=history.observation_id,
                ),
                PolicyImageInput(
                    artifact=current.screenshot,
                    role=PolicyImageRole.CURRENT,
                    source_observation_id=current.observation_id,
                ),
            ],
        )

        errors = policy_input_provenance_errors(
            request,
            current_observation=current,
            available_observations=[history, current],
            artifact_manifest=ArtifactManifest(
                artifacts=[history.screenshot, current.screenshot]
            ),
        )

        self.assertEqual(errors, [])
        self.assertEqual(
            [image.role for image in request.image_inputs],
            [PolicyImageRole.HISTORY, PolicyImageRole.CURRENT],
        )

    def test_unknown_history_observation_is_rejected(self) -> None:
        current = Observation(
            observation_id="obs_current",
            screenshot=image_artifact("b"),
        )
        unknown_history = image_artifact("a")
        request = PolicyRequest(
            model="model",
            user_prompt="act",
            image_inputs=[
                PolicyImageInput(
                    artifact=unknown_history,
                    role=PolicyImageRole.HISTORY,
                    source_observation_id="obs_unknown",
                ),
                PolicyImageInput(
                    artifact=current.screenshot,
                    role=PolicyImageRole.CURRENT,
                    source_observation_id=current.observation_id,
                ),
            ],
        )

        errors = policy_input_provenance_errors(
            request,
            current_observation=current,
            available_observations=[current],
            artifact_manifest=ArtifactManifest(
                artifacts=[unknown_history, current.screenshot]
            ),
        )

        self.assertIn("image_0_source_observation_unknown", errors)


if __name__ == "__main__":
    unittest.main()
