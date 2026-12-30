import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from .model import ProbTxPert
from .train import prepare, run_epoch


class Graph(nn.Embedding):
    def forward(self):
        return self.weight


class MockBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(12, 64)
        self.pert_model = Graph(6, 64)
        self.decoder = nn.Linear(64, 12)

    def cntr_model(self, x):
        return (self.encoder(x),)


class TestProb(unittest.TestCase):
    def test_train(self):
        torch.manual_seed(22)
        x = np.random.default_rng(22).random((20, 12), dtype=np.float32)
        targets = list("abcdef")
        genes = list("abcghijklmno")
        dm = SimpleNamespace(
            control_data_train=SimpleNamespace(
                X=x, obs=pd.DataFrame({"batch": [1] * 10 + [2] * 10})
            ),
            treatment_data=SimpleNamespace(
                obs=pd.DataFrame(
                    {"batch": [1, 2] * 6, "condition": list("aabbccddeeff")}
                )
            ),
            condition_group=dict(
                train=["a", "b", "ctrl"], val=["c", "d"], test=["e", "f"]
            ),
            pert2id={g: i for i, g in enumerate(targets)},
        )
        bank, groups = prepare(dm, 3, 1)
        for batch, (mean, reps, w) in bank.items():
            pool = x[(batch - 1) * 10 : batch * 10]
            np.testing.assert_allclose(mean, pool.mean(0))
            self.assertTrue(all((pool == r).all(1).any() for r in reps))
            self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
        args = SimpleNamespace(conditions=2, draws=2, weight=0.5, micro=1)
        for mode in ("base", "token", "prob", "jvp"):
            net = ProbTxPert(MockBase(), genes, targets, 16, 2, 3, 1, mode)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            run_epoch(net, x, bank, groups["train"], args, opt)
            if mode in ("prob", "jvp"):
                self.assertGreater(net.gate.weight.grad.abs().sum().item(), 0)
                self.assertGreater(net.graph_proj.weight.grad.abs().sum().item(), 0)
            result = run_epoch(net, x, bank, groups["val"], args)
            self.assertTrue(np.isfinite(result[:2]).all())
            self.assertEqual(result[2].shape, (2, 12))
            np.testing.assert_allclose(
                result[2], run_epoch(net, x, bank, groups["val"], args)[2]
            )
