"""Pre-execution validation for observation-relative computer-use actions."""

from __future__ import annotations

from cuaroll.schema import (
    Action,
    Click,
    CoordinateSpace,
    DoubleClick,
    Drag,
    Move,
    Observation,
    Point,
    Scroll,
)


def _action_points(action: Action) -> list[tuple[str, Point]]:
    if isinstance(action, (Click, DoubleClick, Move)):
        return [("point", action.point)]
    if isinstance(action, Drag):
        points = [("end", action.end)]
        if action.start is not None:
            points.insert(0, ("start", action.start))
        return points
    if isinstance(action, Scroll) and action.point is not None:
        return [("point", action.point)]
    return []


def action_coordinate_errors(
    action: Action,
    observation: Observation,
) -> list[str]:
    """Return deterministic errors before an action can reach an executor.

    Model-pixel coordinates are pixel indices into the exact screenshot used
    for the step, so their upper bounds are exclusive. Normalized coordinates
    use the closed interval ``[0, 1]``. Logical and physical pixels require
    target-display geometry that the v0.1 environment port does not expose and
    are therefore rejected rather than guessed.
    """

    width = observation.screenshot.width
    height = observation.screenshot.height
    if width is None or height is None:
        return ["observation_dimensions_missing"]

    errors: list[str] = []
    for name, point in _action_points(action):
        if point.space == CoordinateSpace.NORMALIZED:
            if not (0.0 <= point.x <= 1.0 and 0.0 <= point.y <= 1.0):
                errors.append(f"{name}_normalized_out_of_bounds")
        elif point.space == CoordinateSpace.MODEL_PIXELS:
            if not (0.0 <= point.x < width and 0.0 <= point.y < height):
                errors.append(f"{name}_model_pixels_out_of_bounds")
        else:
            errors.append(f"{name}_{point.space.value}_geometry_unavailable")
    return sorted(set(errors))
