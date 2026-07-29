"""OpenAI-compatible multimodal policy backend."""

from __future__ import annotations

import base64
import time
from typing import Any

import httpx

from cuaroll.schema import ArtifactRef, PolicyRequest, PolicyResponse, TokenUsage
from cuaroll.trace import LocalArtifactStore


class OpenAICompatiblePolicy:
    """Call a remote chat-completions endpoint without persisting credentials."""

    def __init__(
        self,
        *,
        base_url: str,
        artifact_store: LocalArtifactStore,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.artifact_store = artifact_store
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.transport = transport

    def _data_url(self, image_ref: ArtifactRef) -> str:
        content = self.artifact_store.read_bytes(image_ref)
        encoded = base64.b64encode(content).decode("ascii")
        return f"data:{image_ref.media_type};base64,{encoded}"

    async def generate(self, request: PolicyRequest) -> PolicyResponse:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": request.user_prompt}]
        user_content.extend(
            {
                "type": "image_url",
                "image_url": {"url": self._data_url(image_input.artifact)},
            }
            for image_input in request.image_inputs
        )
        messages: list[dict[str, Any]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": user_content})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        started = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=self.timeout_s,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": request.model,
                    "messages": messages,
                    "temperature": request.temperature,
                    "max_tokens": request.max_tokens,
                },
            )
            response.raise_for_status()
        latency_ms = (time.perf_counter() - started) * 1000
        payload = response.json()
        choice = payload["choices"][0]
        content = choice["message"].get("content", "")
        if isinstance(content, list):
            raw_text = "".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        else:
            raw_text = str(content)
        usage = payload.get("usage") or {}
        return PolicyResponse(
            request_id=request.request_id,
            response_id=payload.get("id"),
            raw_text=raw_text,
            finish_reason=choice.get("finish_reason"),
            usage=TokenUsage(
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
            ),
            latency_ms=latency_ms,
            provider_metadata={
                "created": payload.get("created"),
                "system_fingerprint": payload.get("system_fingerprint"),
            },
        )
