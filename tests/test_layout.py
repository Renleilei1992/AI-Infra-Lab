import contextlib
import io
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs/01-profiling"))
from layout import describe, main


class LayoutTest(unittest.TestCase):
    def test_offsets(self):
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        with contextlib.redirect_stdout(io.StringIO()):
            for view, expected in [
                (x.T, [[0, 3], [1, 4], [2, 5]]),
                (x.T.contiguous(), [[0, 1], [2, 3], [4, 5]]),
                (x[:, 1:], [[1, 2], [4, 5]]),
            ]:
                self.assertEqual(describe("view", view, x), expected)

    def test_aliasing(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main()
        self.assertIn("99.0 1.0", output.getvalue())
