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
from cuaroll.schema import PolicyRequest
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
            policy = OpenAICompatiblePolicy(
                base_url="http://model.local/v1",
                artifact_store=store,
                api_key="secret",
                transport=httpx.MockTransport(handler),
            )
            response = asyncio.run(
                policy.generate(
                    PolicyRequest(
                        model="opencua-7b",
                        user_prompt="Click the target.",
                        image_refs=[artifact],
                    )
                )
            )

        self.assertEqual(captured["authorization"], "Bearer secret")
        payload = captured["payload"]
        assert isinstance(payload, dict)
        image_url = payload["messages"][0]["content"][1]["image_url"]["url"]
        self.assertTrue(image_url.startswith("data:image/png;base64,"))
        self.assertEqual(response.raw_text, "Action: click(12, 34)")
        self.assertEqual(response.usage.total_tokens, 110)
