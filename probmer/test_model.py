"""Synthetic checks for identity initialization and differentiable propagation."""

import unittest
import torch
from torch import nn

from .model import ProbMer


class FakeGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Parameter(torch.randn(3, 4))

    def forward(self):
        return self.features


class FakeBasal(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 4)

    def forward(self, x):
        return self.linear(x), None, None


class FakeBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.cntr_model = FakeBasal()
        self.pert_model = FakeGraph()
        self.decoder = nn.Linear(4, 8)
        self.output_dim = 8
        self.no_basal_model = False


class ModelTest(unittest.TestCase):
    def test_identity_initialization_and_responsive_gradients(self):
        torch.manual_seed(7)
        base = FakeBase()
        model = ProbMer(base, 8, torch.tensor([[0, 1, 2],
                                               [1, 3, 5],
                                               [2, 4, 6]]),
                        latent=4, width=8, heads=2, depth=2, dropout=0)
        x = torch.randn(2, 8)
        controls = x[:, None] + torch.randn(2, 3, 8) * 0.2
        ids = torch.tensor([0, 2])
        prediction, layers = model(x, ids, controls, return_layers=True)
        expected = base.decoder(base.cntr_model(x)[0] + base.pert_model()[ids])
        torch.testing.assert_close(prediction, expected)
        self.assertEqual(len(layers), 2)
        self.assertTrue(torch.isfinite(layers[-1][1]).all())
        self.assertTrue((layers[-1][1] >= 0).all())
        prediction.square().mean().backward()
        self.assertIsNotNone(model.alpha.grad)
        model.zero_grad()
        with torch.no_grad():
            model.alpha.fill_(0.1)
        model(x, ids, controls).square().mean().backward()
        self.assertIsNotNone(model.blocks[0].attn.in_proj_weight.grad)


if __name__ == "__main__":
    unittest.main()
