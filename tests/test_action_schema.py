import unittest

from pydantic import TypeAdapter, ValidationError

from cuaroll.core import action_coordinate_errors
from cuaroll.schema import (
    Action,
    ArtifactRef,
    Click,
    CoordinateSpace,
    Drag,
    Hotkey,
    Observation,
    Point,
    Scroll,
    Wait,
)


class ActionSchemaTests(unittest.TestCase):
    @staticmethod
    def _observation() -> Observation:
        return Observation(
            screenshot=ArtifactRef(
                sha256="a" * 64,
                uri=f"sha256:{'a' * 64}",
                media_type="image/png",
                size_bytes=1,
                width=100,
                height=80,
            )
        )

    def test_action_discriminated_union_round_trip(self) -> None:
        adapter = TypeAdapter(Action)
        action = Click(point=Point(x=12, y=34, space=CoordinateSpace.MODEL_PIXELS))

        encoded = adapter.dump_json(action)
        decoded = adapter.validate_json(encoded)

        self.assertIsInstance(decoded, Click)
        assert isinstance(decoded, Click)
        self.assertEqual(decoded.point.x, 12)
        self.assertEqual(decoded.point.space, CoordinateSpace.MODEL_PIXELS)

    def test_hotkey_requires_multiple_keys(self) -> None:
        adapter = TypeAdapter(Action)
        action = adapter.validate_python({"type": "hotkey", "keys": ["ctrl", "l"]})

        self.assertIsInstance(action, Hotkey)
        assert isinstance(action, Hotkey)
        self.assertEqual(action.keys, ["ctrl", "l"])

    def test_non_finite_and_unbounded_actions_are_rejected(self) -> None:
        for action in (
            lambda: Point(x=float("inf"), y=1),
            lambda: Scroll(delta=float("nan")),
            lambda: Scroll(delta=100_001),
            lambda: Wait(seconds=float("inf")),
            lambda: Wait(seconds=61),
        ):
            with self.subTest(action=action), self.assertRaises(ValidationError):
                action()

    def test_all_pointer_locations_use_observation_relative_bounds(self) -> None:
        observation = self._observation()

        self.assertEqual(
            action_coordinate_errors(
                Drag(
                    start=Point(x=0, y=0),
                    end=Point(x=99, y=79),
                ),
                observation,
            ),
            [],
        )
        self.assertEqual(
            action_coordinate_errors(
                Drag(
                    start=Point(x=-1, y=0),
                    end=Point(x=100, y=79),
                ),
                observation,
            ),
            [
                "end_model_pixels_out_of_bounds",
                "start_model_pixels_out_of_bounds",
            ],
        )
        self.assertEqual(
            action_coordinate_errors(
                Scroll(
                    delta=1,
                    point=Point(
                        x=1,
                        y=1,
                        space=CoordinateSpace.NORMALIZED,
                    ),
                ),
                observation,
            ),
            [],
        )
        self.assertEqual(
            action_coordinate_errors(
                Click(
                    point=Point(
                        x=1,
                        y=1,
                        space=CoordinateSpace.PHYSICAL_PIXELS,
                    )
                ),
                observation,
            ),
            ["point_physical_pixels_geometry_unavailable"],
        )
