import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "labs/01-profiling/benchmark.py"


class BenchmarkTest(unittest.TestCase):
    def test_cpu_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "runs/example.json"
            subprocess.run([sys.executable, str(SCRIPT), "--device", "cpu",
                            "--steps", "3", "--pairs", "2", "--batch-size", "7",
                            "--output", str(output)], check=True, capture_output=True, text=True)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["device"], "cpu")
            self.assertEqual(data["batch_size"], 7)
            self.assertEqual(data["loss_check"], "passed")
            for mode in ["each", "deferred"]:
                self.assertEqual(len(data["last_pair_loss"][mode]), 3)
                times = data["ms_per_step"][mode]
                self.assertEqual(len(times), 2)
                self.assertGreater(min(times), 0)
                self.assertEqual(statistics.median(times), data["median_ms_per_step"][mode])

    def test_invalid_steps(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--steps", "0"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("must be positive", result.stderr)
