"""Zero-GPU smoke tests: package imports, option validation, and GNS non-commutativity check."""

import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polar_ozaki_lite import Workspace, polar_ozaki_lite  # noqa: E402
from polar_ozaki_lite.kernel import _validate_options  # noqa: E402


class TestPolarOzakiLiteCPU(unittest.TestCase):
    def test_public_exports(self):
        self.assertTrue(callable(polar_ozaki_lite))
        self.assertTrue(hasattr(Workspace, "allocate"))

    def test_option_validation(self):
        _validate_options("ps3_55", "fp16_scaled", 65536.0)
        _validate_options("ps3_64", "bf16", 65536.0)
        _validate_options("ps2_64", "fp16_scaled", 1.0)
        with self.assertRaises(ValueError):
            _validate_options("invalid", "fp16_scaled", 65536.0)
        with self.assertRaises(ValueError):
            _validate_options("ps3_55", "fp8", 65536.0)
        with self.assertRaises(ValueError):
            _validate_options("ps3_55", "fp16_scaled", 0.0)

    def test_zero_dep_repro_runs(self):
        p = subprocess.run(
            [sys.executable, str(ROOT / "repro" / "repro_gns_bug.py")],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(p.returncode, 0, msg=p.stderr or p.stdout)
        self.assertIn("OFF_QuACK", p.stdout)
        self.assertIn("FIX1", p.stdout)


if __name__ == "__main__":
    unittest.main()
