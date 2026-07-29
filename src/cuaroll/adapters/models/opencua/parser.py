"""Safe parser for common OpenCUA/PyAutoGUI action forms."""

from __future__ import annotations

import ast
import re
from typing import Any, Literal, cast

from cuaroll.core.errors import PolicyOutputError
from cuaroll.schema import (
    Action,
    Click,
    CoordinateSpace,
    DoubleClick,
    Drag,
    Finish,
    Hotkey,
    KeyPress,
    Move,
    Observation,
    Point,
    PolicyResponse,
    Scroll,
    TypeText,
    Wait,
)


class ActionParseError(PolicyOutputError):
    """Raised when a model response does not contain a supported action."""


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise ActionParseError("Action arguments must be Python literals") from exc


def _function_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id.lower() != "pyautogui":
            raise ActionParseError(f"Unsupported action namespace: {node.value.id}")
        return node.attr
    raise ActionParseError("Action must call a named function")


def _extract_candidate(raw_text: str) -> str:
    stripped = raw_text.strip()
    if re.fullmatch(r"(?i)(done|finish|finished|success)", stripped):
        return "finish()"

    action_lines = [
        line.split("Action:", 1)[1].strip()
        for line in stripped.splitlines()
        if "Action:" in line
    ]
    if action_lines:
        return str(action_lines[-1]).strip().strip("`").removesuffix(";").strip()

    fenced = re.findall(r"```(?:python)?\s*(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates = [line.strip() for line in fenced[-1].splitlines() if line.strip()]
        if candidates:
            return str(candidates[-1]).strip().strip("`").removesuffix(";").strip()

    for line in reversed(stripped.splitlines()):
        candidate = line.strip().strip("`").removesuffix(";").strip()
        if re.search(r"[A-Za-z_][A-Za-z0-9_.]*\s*\(.*\)$", candidate):
            return candidate
    raise ActionParseError("No supported action call found")


def _point(x: Any, y: Any) -> Point:
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise ActionParseError("Coordinates must be numeric")
    return Point(x=float(x), y=float(y), space=CoordinateSpace.MODEL_PIXELS)


def _button(value: Any) -> Literal["left", "middle", "right"]:
    if value not in {"left", "middle", "right"}:
        raise ActionParseError(f"Unsupported mouse button: {value}")
    return cast(Literal["left", "middle", "right"], value)


class OpenCUAActionParser:
    """Parse one whitelisted call without executing model-provided code."""

    version = "opencua-v1"

    def parse(self, response: PolicyResponse, observation: Observation) -> Action:
        del observation
        candidate = _extract_candidate(response.raw_text)
        try:
            expression = ast.parse(candidate, mode="eval").body
        except SyntaxError as exc:
            raise ActionParseError(f"Invalid action syntax: {candidate}") from exc
        if not isinstance(expression, ast.Call):
            raise ActionParseError("Action must be a function call")

        name = _function_name(expression.func).replace("_", "").lower()
        args = [_literal(arg) for arg in expression.args]
        kwargs = {
            keyword.arg: _literal(keyword.value)
            for keyword in expression.keywords
            if keyword.arg
        }

        def value(index: int, *names: str, default: Any = None) -> Any:
            if index < len(args):
                return args[index]
            for key in names:
                if key in kwargs:
                    return kwargs[key]
            return default

        if name in {"finish", "done"}:
            reason = value(0, "reason")
            return Finish(reason=str(reason) if reason is not None else None)

        if name in {"click", "rightclick", "doubleclick"}:
            point = _point(value(0, "x"), value(1, "y"))
            if name == "doubleclick":
                return DoubleClick(
                    point=point,
                    button=_button(kwargs.get("button", "left")),
                )
            button = (
                "right"
                if name == "rightclick"
                else _button(kwargs.get("button", "left"))
            )
            return Click(point=point, button=button)

        if name in {"moveto", "move"}:
            return Move(
                point=_point(value(0, "x"), value(1, "y")),
                duration_s=value(2, "duration"),
            )

        if name in {"dragto", "drag"}:
            return Drag(
                end=_point(value(0, "x"), value(1, "y")),
                duration_s=value(2, "duration"),
                button=_button(kwargs.get("button", "left")),
            )

        if name == "scroll":
            return Scroll(delta=float(value(0, "clicks", "delta")))

        if name in {"write", "typewrite", "type", "typetext"}:
            text = value(0, "message", "text")
            if not isinstance(text, str):
                raise ActionParseError("Text action requires a string")
            return TypeText(text=text, interval_s=value(1, "interval"))

        if name in {"press", "keypress"}:
            key = value(0, "key")
            if not isinstance(key, str):
                raise ActionParseError("Key action requires a string")
            return KeyPress(key=key, presses=int(value(1, "presses", default=1)))

        if name == "hotkey":
            keys = [str(item) for item in args]
            if not keys and isinstance(kwargs.get("keys"), (list, tuple)):
                keys = [str(item) for item in kwargs["keys"]]
            return Hotkey(keys=keys)

        if name in {"wait", "sleep"}:
            return Wait(seconds=float(value(0, "seconds", default=1.0)))

        raise ActionParseError(f"Unsupported action function: {name}")
