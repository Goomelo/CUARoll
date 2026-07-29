from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

from cuaroll.adapters.policy import OpenAICompatiblePolicy
from cuaroll.schema import (
    Observation,
    PolicyImageInput,
    PolicyImageRole,
    PolicyRequest,
)
from cuaroll.trace import LocalArtifactStore


class OpenAICompatiblePolicyTests(unittest.TestCase):
    def test_multimodal_request_and_response_parsing(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["authorization"] = request.headers.get("authorization")
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "response-1",
                    "choices": [
                        {
                            "message": {"content": "Action: click(12, 34)"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 10,
                        "total_tokens": 110,
                    },
                },
            )

        with tempfile.TemporaryDirectory() as directory:
            store = LocalArtifactStore(Path(directory))
            image_buffer = BytesIO()
            Image.new("RGB", (2, 2), color="white").save(image_buffer, format="PNG")
            artifact = store.put_bytes(
                image_buffer.getvalue(),
                media_type="image/png",
                width=2,
                height=2,
            )
            second_buffer = BytesIO()
            Image.new("RGB", (2, 2), color="black").save(second_buffer, format="PNG")
            second_artifact = store.put_bytes(
                second_buffer.getvalue(),
                media_type="image/png",
                width=2,
                height=2,
            )
            policy = OpenAICompatiblePolicy(
                base_url="http://model.local/v1",
                artifact_store=store,
                api_key="secret",
                transport=httpx.MockTransport(handler),
            )
            history = Observation(screenshot=artifact)
            observation = Observation(screenshot=second_artifact)
            response = asyncio.run(
                policy.generate(
                    PolicyRequest(
                        model="opencua-7b",
                        user_prompt="Click the target.",
                        image_inputs=[
                            PolicyImageInput(
                                artifact=history.screenshot,
                                role=PolicyImageRole.HISTORY,
                                source_observation_id=history.observation_id,
                            ),
                            PolicyImageInput(
                                artifact=observation.screenshot,
                                role=PolicyImageRole.CURRENT,
                                source_observation_id=observation.observation_id,
                            )
                        ],
                    )
                )
            )

        self.assertEqual(captured["authorization"], "Bearer secret")
        payload = captured["payload"]
        assert isinstance(payload, dict)
        first_image_url = payload["messages"][0]["content"][1]["image_url"]["url"]
        second_image_url = payload["messages"][0]["content"][2]["image_url"]["url"]
        self.assertTrue(first_image_url.startswith("data:image/png;base64,"))
        self.assertTrue(second_image_url.startswith("data:image/png;base64,"))
        self.assertNotEqual(first_image_url, second_image_url)
        self.assertEqual(response.raw_text, "Action: click(12, 34)")
        self.assertEqual(response.usage.total_tokens, 110)
        self.assertIsNone(response.generation_provenance)
