import unittest

from pydantic import ValidationError

from cuaroll.core import decide_trainability, policy_request_sha256, raw_text_sha256
from cuaroll.schema import (
    ArtifactIntegrityReport,
    ArtifactManifest,
    ArtifactRef,
    Click,
    CUATrajectory,
    EnvironmentSpec,
    ExecutionResult,
    FailureDomain,
    FailureEvidence,
    HealthEvidence,
    HealthReport,
    HealthStatus,
    HealthSummary,
    Observation,
    Point,
    PolicyGenerationProvenance,
    PolicyImageInput,
    PolicyImageRole,
    PolicyRequest,
    PolicyResponse,
    PolicySpec,
    RewardOutcome,
    RewardResult,
    SampledToken,
    StepTrace,
    TaskSpec,
    Termination,
    TerminationKind,
    TokenUsage,
    TrainingPurpose,
)


def valid_trajectory() -> CUATrajectory:
    artifact = ArtifactRef(
        sha256="a" * 64,
        uri=f"sha256:{'a' * 64}",
        media_type="image/png",
        size_bytes=1,
        width=100,
        height=80,
    )
    health = HealthReport(status=HealthStatus.HEALTHY)
    observation = Observation(screenshot=artifact)
    request = PolicyRequest(
        request_id="req_1",
        model="model",
        user_prompt="act",
        image_inputs=[
            PolicyImageInput(
                artifact=artifact,
                role=PolicyImageRole.CURRENT,
                source_observation_id=observation.observation_id,
            )
        ],
    )
    policy = PolicySpec(
        policy_id="policy",
        model="model",
        checkpoint="checkpoint-1",
        backend="test-backend",
        backend_version="1.2.3",
        tokenizer_id="test-tokenizer",
        tokenizer_revision="revision-1",
    )
    raw_text = "Action: click(10, 20)"
    response = PolicyResponse(
        request_id=request.request_id,
        raw_text=raw_text,
        usage=TokenUsage(completion_tokens=1),
        generation_provenance=PolicyGenerationProvenance(
            policy_checkpoint="checkpoint-1",
            backend="test-backend",
            backend_version="1.2.3",
            tokenizer_id="test-tokenizer",
            tokenizer_revision="revision-1",
            request_sha256=policy_request_sha256(request),
            raw_text_sha256=raw_text_sha256(raw_text),
            sampled_tokens=[SampledToken(token_id=42, logprob=-0.1)],
        ),
        latency_ms=1,
    )
    return CUATrajectory(
        task=TaskSpec(task_id="task", instruction="test"),
        environment=EnvironmentSpec(
            environment_id="env",
            adapter="test",
            platform="test",
        ),
        policy=policy,
        steps=[
            StepTrace(
                step_id=0,
                observation=observation,
                policy_request=request,
                policy_response=response,
                parsed_action=Click(point=Point(x=10, y=20)),
                execution=ExecutionResult(
                    accepted=True,
                    dry_run=False,
                    executed_events=[{"type": "click", "x": 10, "y": 20}],
                ),
                health_before=health,
                health_after=health,
            )
        ],
        reward=RewardResult(
            execution_valid=True,
            score=1,
            outcome=RewardOutcome.SUCCESS,
            verifier_id="test",
            verifier_version="1",
        ),
        termination=Termination(kind=TerminationKind.SUCCESS, reason="done", step_id=0),
        preflight_health=health,
        final_health=health,
        health_summary=HealthSummary(
            reports_checked=4,
            all_required_checks_healthy=True,
            preflight_status=HealthStatus.HEALTHY,
            final_status=HealthStatus.HEALTHY,
        ),
        artifact_manifest=ArtifactManifest(artifacts=[artifact]),
        artifact_integrity=ArtifactIntegrityReport(
            verified=True,
            checked_artifacts=1,
        ),
    )


class GateTests(unittest.TestCase):
    def test_observation_requires_a_sized_image_artifact(self) -> None:
        invalid_artifacts = (
            ArtifactRef(
                sha256="b" * 64,
                uri=f"sha256:{'b' * 64}",
                media_type="application/octet-stream",
                size_bytes=1,
            ),
            ArtifactRef(
                sha256="c" * 64,
                uri=f"sha256:{'c' * 64}",
                media_type="image/png",
                size_bytes=1,
            ),
        )
        for artifact in invalid_artifacts:
            with self.subTest(media_type=artifact.media_type), self.assertRaises(
                ValidationError
            ):
                Observation(screenshot=artifact)

    def test_policy_request_requires_at_least_one_image(self) -> None:
        with self.assertRaises(ValidationError):
            PolicyRequest(model="model", user_prompt="act", image_inputs=[])

    def test_healthy_report_cannot_contain_failing_evidence(self) -> None:
        with self.assertRaises(ValidationError):
            HealthReport(
                status=HealthStatus.HEALTHY,
                evidence=[
                    HealthEvidence(
                        probe="window_focus",
                        ok=False,
                        message="unexpected updater popup",
                    )
                ],
            )

    def test_complete_live_success_is_admitted_by_purpose(self) -> None:
        decision = decide_trainability(valid_trajectory())

        self.assertTrue(decision.trainable)
        self.assertTrue(decision.for_purpose(TrainingPurpose.SFT).admitted)
        self.assertTrue(decision.for_purpose(TrainingPurpose.PREFERENCE).admitted)
        self.assertTrue(decision.for_purpose(TrainingPurpose.OFFLINE_RL).admitted)
        self.assertTrue(decision.for_purpose(TrainingPurpose.ONLINE_RL).admitted)

    def test_zero_step_success_is_rejected_for_all_training(self) -> None:
        item = valid_trajectory()
        item.steps = []
        item.health_summary = HealthSummary(
            reports_checked=2,
            all_required_checks_healthy=True,
            preflight_status=HealthStatus.HEALTHY,
            final_status=HealthStatus.HEALTHY,
        )

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn("no_interaction_steps", decision.reasons)
        self.assertTrue(decision.for_purpose(TrainingPurpose.ANALYSIS).admitted)

    def test_dry_run_is_analysis_only(self) -> None:
        item = valid_trajectory()
        assert item.steps[0].execution is not None
        item.steps[0].execution.dry_run = True

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn("step_0_execution_is_dry_run", decision.reasons)

    def test_unknown_or_degraded_health_is_rejected(self) -> None:
        for status in (HealthStatus.UNKNOWN, HealthStatus.DEGRADED):
            with self.subTest(status=status):
                item = valid_trajectory()
                item.final_health = HealthReport(status=status)
                item.health_summary = HealthSummary(
                    reports_checked=4,
                    all_required_checks_healthy=False,
                    preflight_status=HealthStatus.HEALTHY,
                    final_status=status,
                    non_healthy_statuses=[status],
                )

                decision = decide_trainability(item)

                self.assertFalse(decision.trainable)
                self.assertIn("final_health_not_healthy", decision.reasons)

    def test_request_response_mismatch_is_rejected(self) -> None:
        item = valid_trajectory()
        assert item.steps[0].policy_response is not None
        item.steps[0].policy_response.request_id = "req_other"

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn("step_0_request_response_mismatch", decision.reasons)

    def test_policy_request_must_include_the_current_observation(self) -> None:
        item = valid_trajectory()
        request = item.steps[0].policy_request
        assert request is not None
        observation = item.steps[0].observation
        request.image_inputs = [
            PolicyImageInput(
                artifact=observation.screenshot,
                role=PolicyImageRole.AUXILIARY,
            )
        ]

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn("step_0_current_image_count_invalid", decision.reasons)

    def test_policy_request_model_must_match_policy_identity(self) -> None:
        item = valid_trajectory()
        request = item.steps[0].policy_request
        assert request is not None
        request.model = "different-model"

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn("step_0_policy_model_mismatch", decision.reasons)

    def test_policy_request_image_must_match_manifest_and_source(self) -> None:
        item = valid_trajectory()
        request = item.steps[0].policy_request
        assert request is not None
        observation = item.steps[0].observation
        untracked = ArtifactRef(
            sha256="b" * 64,
            uri=f"sha256:{'b' * 64}",
            media_type="image/png",
            size_bytes=1,
            width=100,
            height=80,
        )
        request.image_inputs = [
            PolicyImageInput(
                artifact=untracked,
                role=PolicyImageRole.CURRENT,
                source_observation_id=observation.observation_id,
            )
        ]

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn("step_0_image_0_artifact_untracked", decision.reasons)
        self.assertIn("step_0_current_image_artifact_mismatch", decision.reasons)
        self.assertIn("step_0_image_0_source_artifact_mismatch", decision.reasons)

    def test_termination_step_must_reference_a_real_step(self) -> None:
        item = valid_trajectory()
        item.termination = Termination(
            kind=TerminationKind.SUCCESS,
            reason="done",
            step_id=99,
        )

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn("termination_step_reference_invalid", decision.reasons)

        payload = valid_trajectory().model_dump(mode="json")
        payload["termination"]["step_id"] = 99
        with self.assertRaises(ValidationError):
            CUATrajectory.model_validate(payload)

    def test_partial_reward_is_not_sft_success(self) -> None:
        item = valid_trajectory()
        item.reward = RewardResult(
            execution_valid=True,
            score=0.5,
            outcome=RewardOutcome.PARTIAL,
            verifier_id="test",
            verifier_version="1",
        )
        item.termination = Termination(
            kind=TerminationKind.COMPLETED,
            reason="partial",
            step_id=0,
        )

        decision = decide_trainability(item)

        self.assertFalse(decision.for_purpose(TrainingPurpose.SFT).admitted)
        self.assertTrue(decision.for_purpose(TrainingPurpose.PREFERENCE).admitted)
        self.assertTrue(decision.for_purpose(TrainingPurpose.ONLINE_RL).admitted)

    def test_out_of_bounds_action_is_rejected_even_with_execution_evidence(self) -> None:
        item = valid_trajectory()
        item.steps[0].parsed_action = Click(point=Point(x=100, y=20))

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertIn(
            "step_0_point_model_pixels_out_of_bounds",
            decision.reasons,
        )

    def test_system_incident_rejects_training_without_overwriting_outcome(self) -> None:
        item = valid_trajectory()
        item.incidents.append(
            FailureEvidence(
                domain=FailureDomain.ENVIRONMENT,
                code="release_failed",
                message="cleanup failed",
            )
        )

        decision = decide_trainability(item)

        self.assertFalse(decision.trainable)
        self.assertTrue(decision.system_failure)
        assert item.termination is not None
        self.assertEqual(item.termination.kind, TerminationKind.SUCCESS)

    def test_rl_requires_native_generation_provenance_and_policy_identity(self) -> None:
        item = valid_trajectory()
        item.policy.checkpoint = None
        item.policy.backend_version = None
        item.policy.tokenizer_id = None
        item.policy.tokenizer_revision = None
        assert item.steps[0].policy_response is not None
        item.steps[0].policy_response.generation_provenance = None

        decision = decide_trainability(item)
        for purpose in (TrainingPurpose.OFFLINE_RL, TrainingPurpose.ONLINE_RL):
            with self.subTest(purpose=purpose):
                admission = decision.for_purpose(purpose)
                self.assertFalse(admission.admitted)
                prefix = f"{purpose.value}_step_0"
                self.assertIn(f"{prefix}_policy_checkpoint_missing", admission.reasons)
                self.assertIn(
                    f"{prefix}_policy_backend_version_missing",
                    admission.reasons,
                )
                self.assertIn(
                    f"{prefix}_policy_tokenizer_id_missing",
                    admission.reasons,
                )
                self.assertIn(
                    f"{prefix}_policy_tokenizer_revision_missing",
                    admission.reasons,
                )
                self.assertIn(
                    f"{prefix}_generation_provenance_missing",
                    admission.reasons,
                )
        self.assertTrue(
            decision.for_purpose(TrainingPurpose.PREFERENCE).admitted
        )

    def test_tampered_request_and_response_break_all_training_provenance(self) -> None:
        item = valid_trajectory()
        request = item.steps[0].policy_request
        response = item.steps[0].policy_response
        assert request is not None
        assert response is not None
        request.user_prompt = "tampered prompt"
        response.raw_text = "Action: click(11, 21)"

        decision = decide_trainability(item)

        for purpose in (TrainingPurpose.OFFLINE_RL, TrainingPurpose.ONLINE_RL):
            reasons = decision.for_purpose(purpose).reasons
            self.assertIn(
                f"{purpose.value}_step_0_generation_request_digest_mismatch",
                reasons,
            )
            self.assertIn(
                f"{purpose.value}_step_0_generation_raw_text_digest_mismatch",
                reasons,
            )
        self.assertIn(
            "step_0_generation_request_digest_mismatch",
            decision.reasons,
        )
        self.assertIn(
            "step_0_generation_raw_text_digest_mismatch",
            decision.reasons,
        )
        self.assertFalse(decision.for_purpose(TrainingPurpose.SFT).admitted)
        self.assertFalse(
            decision.for_purpose(TrainingPurpose.PREFERENCE).admitted
        )

    def test_generation_policy_identity_mismatch_rejects_rl(self) -> None:
        item = valid_trajectory()
        response = item.steps[0].policy_response
        assert response is not None
        provenance = response.generation_provenance
        assert provenance is not None
        provenance.policy_checkpoint = "different-checkpoint"
        provenance.backend_version = "different-backend-version"
        provenance.tokenizer_revision = "different-tokenizer-revision"

        decision = decide_trainability(item)

        reasons = decision.for_purpose(TrainingPurpose.ONLINE_RL).reasons
        self.assertIn(
            "online_rl_step_0_generation_policy_checkpoint_mismatch",
            reasons,
        )
        self.assertIn(
            "online_rl_step_0_generation_backend_version_mismatch",
            reasons,
        )
        self.assertIn(
            "online_rl_step_0_generation_tokenizer_revision_mismatch",
            reasons,
        )

    def test_incomplete_sampled_token_evidence_rejects_rl(self) -> None:
        item = valid_trajectory()
        response = item.steps[0].policy_response
        assert response is not None
        response.usage.completion_tokens = 2

        decision = decide_trainability(item)

        self.assertIn(
            "online_rl_step_0_generation_completion_token_count_mismatch",
            decision.for_purpose(TrainingPurpose.ONLINE_RL).reasons,
        )

    def test_rejected_execution_requires_failure_evidence(self) -> None:
        with self.assertRaises(ValidationError):
            ExecutionResult(accepted=False, dry_run=False)

    def test_invalid_verifier_cannot_assert_score_or_outcome(self) -> None:
        failure = FailureEvidence(
            domain=FailureDomain.VERIFIER,
            code="verifier_failed",
            message="verifier crashed",
        )
        with self.assertRaises(ValidationError):
            RewardResult(
                execution_valid=False,
                score=0,
                outcome=RewardOutcome.FAILURE,
                verifier_id="test",
                verifier_version="1",
                failure=failure,
            )

    def test_non_finite_reward_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            RewardResult(
                execution_valid=True,
                score=float("nan"),
                outcome=RewardOutcome.FAILURE,
                verifier_id="test",
                verifier_version="1",
            )

    def test_sampled_token_ids_and_logprobs_are_bounded(self) -> None:
        for token in (
            lambda: SampledToken(token_id=-1, logprob=-0.1),
            lambda: SampledToken(token_id=1, logprob=0.1),
            lambda: SampledToken(token_id=1, logprob=float("nan")),
        ):
            with self.subTest(token=token), self.assertRaises(ValidationError):
                token()

    def test_generation_provenance_cannot_claim_a_reconstructed_source(self) -> None:
        item = valid_trajectory()
        response = item.steps[0].policy_response
        assert response is not None
        provenance = response.generation_provenance
        assert provenance is not None
        payload = provenance.model_dump(mode="json")
        payload["source"] = "reconstructed"

        with self.assertRaises(ValidationError):
            PolicyGenerationProvenance.model_validate(payload)

    def test_threshold_and_explicit_outcome_must_agree(self) -> None:
        with self.assertRaises(ValidationError):
            RewardResult(
                execution_valid=True,
                score=0.5,
                success_threshold=0.8,
                outcome=RewardOutcome.SUCCESS,
                verifier_id="test",
                verifier_version="1",
            )
