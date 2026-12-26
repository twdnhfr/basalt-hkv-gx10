"""Offline checks for exporting a synthetic prompt to basalt-bench."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fixtures
import recall


class BenchFixture(unittest.TestCase):
    def test_exact_bench_input(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "struct"
            args = ["fixtures.py", "--name", "recall", "--target", str(target), "--tokens", "3"]
            with (
                patch.object(sys, "argv", args),
                patch.object(fixtures, "checked_server") as check,
                patch.object(fixtures, "problem", return_value=({}, [], ["1234567"])) as problem,
                patch.object(fixtures, "api", return_value={"prompt": "synthetic input"}),
                patch.object(fixtures, "tokens", return_value=[8, 21, 1002]),
                patch("builtins.print"),
            ):
                fixtures.main()
            check.assert_called_once_with(8080, "muse-hkv-test")
            problem.assert_called_once_with(8080, 3, 428)
            data = target.with_suffix(".ids").read_bytes()
            meta = json.loads(target.with_suffix(".json").read_text())
            self.assertEqual(data, b"8,21,1002\n")
            self.assertEqual(meta["ids_sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(meta["tokens"], 3)

    def test_unexpected_model_stops_before_prompt_generation(self):
        args = ["fixtures.py", "--name", "recall", "--target", "struct", "--alias", "expected"]
        with (
            patch.object(sys, "argv", args),
            patch.object(recall, "api", return_value={"model": "other", "loaded": True, "status": "ok"}),
            patch.object(fixtures, "problem") as problem,
        ):
            with self.assertRaises(SystemExit):
                fixtures.main()
            problem.assert_not_called()


if __name__ == "__main__":
    unittest.main()
