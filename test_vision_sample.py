"""Scenario and command-line regression tests."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from vision_sample import compare, main, render_svg


class ComparisonTests(unittest.TestCase):
    def test_interpretation_matrix(self) -> None:
        for case, offset, count in [
            ("identical", 0, 0), ("global", 12, 0),
            ("local", 0, 64), ("combined", 12, 64),
        ]:
            with self.subTest(case=case):
                report, _, _ = compare(case)
                self.assertEqual(report["status"], "ok")
                self.assertEqual(report["inference"]["estimated_global_rgb_offset"], [offset] * 3)
                self.assertEqual(report["inference"]["roi_changed_pixels"], count)
                self.assertEqual(report["inference"]["roi_changed_bounds"],
                                 [8, 8, 16, 16] if count else None)

    def test_indeterminate_matrix(self) -> None:
        for case, reason in [
            ("clipped", "channel_endpoint"),
            ("occluded", "known_fixture_occlusion"),
            ("bad-control", "nonuniform_control"),
        ]:
            with self.subTest(case=case):
                report, _, _ = compare(case)
                self.assertEqual(report["status"], "indeterminate")
                self.assertIn(reason, report["uncertainty"])
                self.assertIsNone(report["inference"])

    def test_insufficient_control(self) -> None:
        report, _, _ = compare("global", (0, 0, 24, 24))
        self.assertEqual(report["uncertainty"], ["insufficient_control"])

    def test_bounds_and_validation(self) -> None:
        for roi in [(-1, 0, 1, 1), (0, 0, 25, 1), (1, 1, 1, 2), (0, 0, 1.5, 2)]:
            with self.subTest(roi=roi), self.assertRaisesRegex(ValueError, "ROI"):
                compare("global", roi)
        report, _, _ = compare("local", (15, 15, 16, 16))
        self.assertEqual(report["inference"]["roi_changed_bounds"], [15, 15, 16, 16])

    def test_fixture_is_independent_of_roi(self) -> None:
        default, first, second = compare("combined")
        partial, first_again, second_again = compare("combined", (12, 12, 20, 20))
        excluded, _, _ = compare("combined", (16, 8, 20, 16))
        self.assertEqual((first, second), (first_again, second_again))
        self.assertEqual(default["inference"]["roi_changed_pixels"], 64)
        self.assertEqual(partial["inference"]["roi_changed_pixels"], 16)
        self.assertEqual(partial["inference"]["roi_changed_bounds"], [12, 12, 16, 16])
        self.assertEqual(excluded["inference"]["roi_changed_pixels"], 0)
        self.assertEqual(excluded["inference"]["estimated_global_rgb_offset"], [12] * 3)

    def test_unknown_fixture_at_comparison_entry(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown fixture"):
            compare("not-a-fixture")

    def test_determinism_and_svg(self) -> None:
        report, before, after = compare("combined")
        self.assertEqual((report, before, after), compare("combined"))
        svg = ElementTree.fromstring(render_svg(before, after, (8, 8, 16, 16)))
        self.assertEqual(len(svg.findall("{*}rect")), 1155)

    def test_cli_has_no_socket_calls(self) -> None:
        with patch("socket.socket", side_effect=AssertionError("network disabled")), \
             patch("sys.argv", ["vision_sample.py", "combined"]), patch("builtins.print") as out:
            main()
        self.assertEqual(json.loads(out.call_args.args[0])["status"], "ok")

    def test_cli_fails_cleanly_and_does_not_overwrite(self) -> None:
        script = Path(__file__).with_name("vision_sample.py").resolve()
        with tempfile.TemporaryDirectory() as directory:
            def invoke(*args: str) -> subprocess.CompletedProcess:
                return subprocess.run([sys.executable, str(script), *args], cwd=directory,
                                      capture_output=True, text=True, check=False)

            result = invoke("combined", "--svg")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "ok")
            visual = Path(directory, "comparison.svg")
            snapshot = visual.read_bytes()
            for args in [("no-such-fixture",), ("global", "--roi", "0", "0", "25", "1"),
                         ("global", "--svg")]:
                with self.subTest(args=args):
                    result = invoke(*args)
                    self.assertEqual(result.returncode, 2)
                    self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(visual.read_bytes(), snapshot)
