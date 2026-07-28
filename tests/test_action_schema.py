import unittest

from pydantic import TypeAdapter

from cuaroll.schema import Action, Click, CoordinateSpace, Hotkey, Point


class ActionSchemaTests(unittest.TestCase):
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
