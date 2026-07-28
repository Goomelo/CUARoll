"""Conservative secret redaction for persisted event payloads."""

from __future__ import annotations

import re
from typing import Any


class SecretRedactor:
    """Redact known credential fields and credential-shaped strings.

    The implementation intentionally avoids broad patterns such as every key
    containing "token", because token-count telemetry is useful and harmless.
    """

    sensitive_keys = {
        "api_key",
        "authorization",
        "cookie",
        "set-cookie",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
    }
    value_patterns = (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"),
        re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    )

    def redact(self, value: Any) -> Any:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for key, item in value.items():
                normalized = str(key).casefold()
                if normalized in self.sensitive_keys:
                    result[str(key)] = "[REDACTED]"
                else:
                    result[str(key)] = self.redact(item)
            return result
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if isinstance(value, tuple):
            return [self.redact(item) for item in value]
        if isinstance(value, str):
            redacted = value
            for pattern in self.value_patterns:
                redacted = pattern.sub("[REDACTED]", redacted)
            return redacted
        return value
