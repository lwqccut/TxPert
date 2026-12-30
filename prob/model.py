"""K562 single-target residual branch. No dependency on Lightning here."""

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

MIN_K = 2


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        if d % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        )
        a = functional.scaled_dot_product_attention(q, k, v)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class ProbTxPert(nn.Module):
    def __init__(  # noqa: PLR0913, PLR0917
        self,
        base,
        genes,
        targets,
        width=256,
        heads=8,
        depth=4,
        boundary=1,
        mode="prob",
        latent=64,
    ):
        super().__init__()
        if not 1 <= boundary < depth or mode not in ("base", "token", "prob", "jvp"):
            raise ValueError("invalid boundary or mode")
        self.base, self.mode, self.boundary = base, mode, boundary
        if mode == "base":
            return
        # Expression columns and GEARS nodes use different index spaces.
        vocab = {g: i for i, g in enumerate(genes)}
        if len(vocab) != len(genes):
            raise ValueError("duplicate expression names")
        ids = [vocab.setdefault(g, len(vocab)) for g in targets]
        self.register_buffer("ids", torch.tensor(ids))
        self.gene = nn.Embedding(len(vocab), width)
        self.expr = nn.Linear(1, width)
        self.event = nn.Embedding(2, width)
        self.graph_proj = nn.Linear(latent, width, bias=False)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.gate = nn.Linear(3 * width, width)
        self.update = nn.Linear(3 * width, width)
        self.score = nn.Linear(width, 1)
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Linear(2 * width, latent)
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def encode(self, x, p):
        genes = self.expr(x.unsqueeze(-1)) + self.gene.weight[: x.shape[1]]
        return torch.cat((p[:, None], genes), dim=1)

    def prefix(self, x, p):
        h = self.encode(x, p)
        for layer in self.blocks[: self.boundary]:
            h = layer(h)
        return h

    def propagate(self, h, candidates, p, weights):
        # Dimensions B x K x genes. Pair each cell with a null event.
        # Process one candidate at a time to limit attention workspace.
        mean = var = 0.0
        for i, cell in enumerate(candidates.unbind(1)):
            null = self.event.weight[0].expand_as(p)
            pos = self.prefix(cell, p)
            neg = self.prefix(cell, null)
            if self.mode == "prob":
                # Empirical propagation through actual nonlinear blocks.
                for _, layer in enumerate(self.blocks[self.boundary :]):
                    pos, neg = layer(pos), layer(neg)
            diff = pos - neg
            w = weights[:, i, None, None]
            mean = mean + w * diff
            var = var + w * diff.square()
        var = (var - mean.square()).clamp_min(0)
        for number, layer in enumerate(self.blocks[self.boundary :]):
            if self.mode == "jvp":
                # Diagonal Jacobian-square estimate via centered directional
                # differences. Probes approximate the operator, not cell inputs.
                with torch.no_grad():
                    rng = torch.Generator(device=h.device).manual_seed(501 + number)
                    acc = 0.0
                    for _ in range(4):
                        signs = (
                            torch.empty_like(h).bernoulli_(0.5, generator=rng) * 2 - 1
                        )
                        step = 0.01 * var.sqrt() * signs
                        acc = (
                            acc + ((layer(h + step) - layer(h - step)) / 0.02).square()
                        )
                    var = acc / 4
            h = layer(h)
        features = torch.cat((h, mean, torch.log1p(var)), dim=-1)
        return h + self.gate(features).sigmoid() * self.update(features)

    def forward(self, x, idx, candidates=None, weights=None):
        z = self.base.cntr_model(x)[0]
        graph = self.base.pert_model()[idx]
        if self.mode != "base":
            p = self.gene(self.ids[idx]) + self.event.weight[1] + self.graph_proj(graph)
            h = self.prefix(x, p)
            if self.mode == "token":
                for _, layer in enumerate(self.blocks[self.boundary :]):
                    h = layer(h)
            else:
                if candidates is None or candidates.size(1) < MIN_K:
                    raise ValueError("need at least two candidates")
                weights = weights / weights.sum(1, keepdim=True)
                args = h, candidates, p, weights
                h = (
                    checkpoint(self.propagate, *args, use_reentrant=False)
                    if self.training
                    else self.propagate(*args)
                )
            g = h[:, 1:]
            pooled = (self.score(g).softmax(1) * g).sum(1)
            z = z + self.alpha * self.readout(torch.cat((h[:, 0], pooled), 1))
        return self.base.decoder(z + graph)


def corr(a, b):
    return functional.cosine_similarity(
        a - a.mean(-1, True), b - b.mean(-1, True), dim=-1
    )


def objective(y, t, x, weight=0.5):
    # Each row represents one perturbation averaged over matched batches.
    delta = t - x
    err = (y - t).square()
    importance = (delta.abs() / delta.abs().mean(-1, True).clamp_min(1e-6)).clamp(max=5)
    weighted = (err * importance).mean() / importance.mean().clamp_min(1e-6)
    return err.mean() + weight * ((1 - corr(y - x, delta)).mean() + weighted)
