import json
import tempfile
import unittest
from pathlib import Path

from cuaroll.schema.export import export_contracts


class SchemaContractTests(unittest.TestCase):
    def test_committed_contracts_match_models(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        committed = repository_root / "contracts"
        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory)
            export_contracts(generated)

            for generated_path in generated.glob("*.json"):
                committed_path = committed / generated_path.name
                self.assertTrue(committed_path.is_file(), committed_path)
                self.assertEqual(
                    json.loads(generated_path.read_text(encoding="utf-8")),
                    json.loads(committed_path.read_text(encoding="utf-8")),
                )
