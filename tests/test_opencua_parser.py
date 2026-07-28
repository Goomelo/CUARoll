from __future__ import annotations

import unittest

from cuaroll.adapters.models.opencua import ActionParseError, OpenCUAActionParser
from cuaroll.schema import (
    ArtifactRef,
    Click,
    Finish,
    Hotkey,
    Observation,
    PolicyResponse,
    TypeText,
)


def observation() -> Observation:
    return Observation(
        screenshot=ArtifactRef(
            sha256="a" * 64,
            uri=f"sha256:{'a' * 64}",
            media_type="image/png",
            size_bytes=1,
            width=1280,
            height=720,
        )
    )


def response(text: str) -> PolicyResponse:
    return PolicyResponse(request_id="req", raw_text=text, latency_ms=1)


class OpenCUAParserTests(unittest.TestCase):
    def test_parse_supported_actions(self) -> None:
        cases = [
            ("Action: pyautogui.click(x=12, y=34)", Click),
            ("```python\npyautogui.write('hello')\n```", TypeText),
            ("Action: hotkey('ctrl', 'l')", Hotkey),
            ("DONE", Finish),
        ]
        parser = OpenCUAActionParser()
        for raw, expected_type in cases:
            with self.subTest(raw=raw):
                action = parser.parse(response(raw), observation())
                self.assertIsInstance(action, expected_type)

    def test_parse_rejects_arbitrary_code(self) -> None:
        parser = OpenCUAActionParser()

        with self.assertRaises(ActionParseError):
            parser.parse(
                response("Action: __import__('os').system('echo unsafe')"),
                observation(),
            )
