import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs/02-bias-relu"))
from reference import bias_relu


class ReferenceTest(unittest.TestCase):
    def test_broadcast_and_sign(self):
        x = torch.tensor([[-1., 2., -2.], [1., 1., 0.]])
        b = torch.tensor([1., -2., 1.])
        torch.testing.assert_close(bias_relu(x, b), torch.tensor([[0., 0., 0.], [2., 0., 1.]]))

    def test_shapes(self):
        for m, n in [(1, 1), (17, 257), (128, 512), (1024, 4096)]:
            with self.subTest(shape=(m, n)):
                x, b = torch.randn(m, n), torch.randn(n)
                torch.testing.assert_close(bias_relu(x, b), (x + b).clamp_min(0))

    def test_invalid_inputs(self):
        x, b = torch.ones(2, 3), torch.zeros(3)
        for a, c in [(x, b[:2]), (x, b[None, :]), (x[:0], b),
                     (x.T, b[:2]), (x, torch.zeros(6)[::2]),
                     (x, b.clone().requires_grad_()), (x.clone().requires_grad_(), b),
                     (x, b.to("meta")), (x[0], b)]:
            with self.assertRaises(ValueError):
                bias_relu(a, c)
        with self.assertRaises(TypeError):
            bias_relu(x.half(), b)
        with self.assertRaises(TypeError):
            bias_relu(x, b.double())
