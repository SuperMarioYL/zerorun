"""Argument-handling tests for scripts/validate_registry.py (v0.7.0 m4).

The validator is the community-PR gate: it must validate the registry it was
pointed at, or fail — never silently fall back to the default registry and exit
0 for a directory the caller never named.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_validator():
    spec = importlib.util.spec_from_file_location(
        "zerorun_test_validate_registry_args",
        ROOT / "scripts" / "validate_registry.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_main(argv):
    """Run the validator's main() quietly; return (rc, stderr)."""
    validator = _load_validator()
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(err):
        rc = validator.main(list(argv))
    return rc, err.getvalue()


class TestRegistryDirFlag(unittest.TestCase):
    def test_missing_value_is_a_usage_error(self):
        rc, err = _run_main(["--registry-dir"])
        self.assertEqual(rc, 2)
        self.assertIn("--registry-dir needs a directory argument", err)

    def test_empty_value_is_a_usage_error(self):
        rc, err = _run_main(["--registry-dir", ""])
        self.assertEqual(rc, 2)
        self.assertIn("--registry-dir needs a directory argument", err)

    def test_valid_dir_still_passes(self):
        reg_dir = ROOT / "registry"
        if not reg_dir.is_dir():
            self.skipTest("registry/ dir not shipped in this tree")
        rc, err = _run_main(["--registry-dir", str(reg_dir)])
        self.assertEqual(rc, 0, err)

    def test_unreadable_dir_still_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rc, err = _run_main(["--registry-dir", str(Path(td) / "absent")])
        self.assertEqual(rc, 2)
        self.assertIn("not found", err)


if __name__ == "__main__":
    unittest.main()
