import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_kat_paired_risk.py"


def row(pid, score, outcomes=(True, True, True), probe=15):
    return {
        "id": pid, "voc": score, "probe_ms": probe,
        "fixed": {str(k): {"passed": p, "wall_ms": k * 10}
                  for k, p in zip((2, 4, 8), outcomes)},
    }


class PairedRiskCLI(unittest.TestCase):
    def run_eval(self, test, calibration=None):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("calibration.json", "test.json")]
            for path, rows in zip(paths, [calibration or [row("cal", -10)], test]):
                path.write_text(json.dumps(rows), encoding="utf-8")
            return subprocess.run(
                [sys.executable, SCRIPT, "--calibration", paths[0], "--test", paths[1],
                 "--tau-k4", "-13", "--tau-k8", "-11"],
                text=True, capture_output=True, check=False,
            )

    def test_paired_flips_bound_route_edges_and_missing_times(self):
        proc = self.run_eval([
            row("loss", -14, (False, True, True)),
            row("gain", -13, (False, True, False)),
            row("stay", -11, probe=None),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        adaptive = report["test"]["adaptive"]
        self.assertEqual(adaptive["routes"], {"2": 1, "4": 1, "8": 1})
        flips = adaptive["versus_fixed"]["8"]
        self.assertEqual((flips["harmful_flips"], flips["reverse_flips"]), (1, 1))
        self.assertEqual(flips["net_accuracy_delta"], 0)
        self.assertAlmostEqual(flips["low_k_only"]["harmful_rate_upper95"], 0.95 ** .5)
        self.assertEqual(adaptive["probe_plus_fixed_wall_estimate"],
                         {"n": 2, "missing": 1, "p50_ms": 35, "p95_ms": 55})
        self.assertIsNone(report["calibration"]["adaptive"]["versus_fixed"]["8"]
                          ["low_k_only"]["harmful_rate_upper95"])

    def test_zero_flips_small_sample_is_not_zero_risk(self):
        proc = self.run_eval([row(str(i), -15) for i in range(20)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        low = json.loads(proc.stdout)["test"]["adaptive"]["versus_fixed"]["8"]["low_k_only"]
        self.assertAlmostEqual(low["harmful_rate_upper95"], 1 - 0.05 ** (1 / 20))

    def test_rejects_overlap_and_legacy_unpaired_input(self):
        for rows, message in [
            ([row("cal", -14)], "prompt IDs overlap"),
            ({"k_sweeps": [{"k": 8}]}, "paired prompt rows"),
            ([{"id": "unpaired", "voc": -12, "passed": True}], "fixed-K=2"),
            ([row("dup", -12), row("dup", -12)], "duplicate prompt ID"),
        ]:
            with self.subTest(message=message):
                proc = self.run_eval(rows)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(message, proc.stderr)


if __name__ == "__main__":
    unittest.main()
