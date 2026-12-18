import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs/01-profiling"))
from ablation import ORDERS, effects, run, workload


class AblationTest(unittest.TestCase):
    def test_alternating_batch_and_last_step(self):
        x, batches, layers = workload("cpu", 3, 2)
        expected = [(x[:n] + 0.25).sum().item() for n in (24, 16, 24)]
        for mode in ORDERS[0]:
            self.assertEqual(run(mode, x, batches, layers), expected)

    def test_balanced_and_paired(self):
        for order in [*ORDERS, *zip(*ORDERS)]:
            self.assertEqual(set(order), {"base", "A", "B", "AB"})
        diff = effects({"base": 10, "A": 7, "B": 8, "AB": 6})
        self.assertEqual(diff, {"A_without_B": 3, "A_with_B": 2, "B_without_A": 2,
                                "B_with_A": 1, "interaction": 1})

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "needs CUDA")
    def test_cuda_parity(self):
        inputs = workload("cuda", 3, 3)
        expected = run("base", *inputs)
        for mode in ORDERS[0]:
            self.assertEqual(run(mode, *inputs), expected)
