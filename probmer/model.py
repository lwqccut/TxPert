"""Graph-seeded transcriptomic propagation with paired control trajectories."""

import torch
from torch import nn
from torch.nn import functional as F


class PropagationBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(width * 2, width))

    def forward(self, h, mask):
        z = self.norm1(h)
        h = h + self.attn(z, z, z, attn_mask=mask, need_weights=False)[0]
        return h + self.ff(self.norm2(h))


class ProbMer(nn.Module):
    """Keep TxPert's graph encoder, latent addition and decoder.

    The candidate index table has shape [number of perturbations, pool_size].
    Its column indices refer to the expression matrix, not graph node IDs.
    The same candidate pool is used for a target at train and evaluation time.
    """

    def __init__(self, base, gene_count, candidate_ids, latent=64,
                 width=128, heads=4, depth=3, dropout=0.1):
        super().__init__()
        self.base = base
        if candidate_ids.ndim != 2 or candidate_ids.min() < 0 or candidate_ids.max() >= gene_count:
            raise ValueError("invalid candidate expression indices")
        self.register_buffer("candidate_ids", candidate_ids.long())
        self.gene = nn.Embedding(gene_count, width)
        self.expr = nn.Linear(1, width)
        self.seed = nn.Linear(latent, width)
        self.null_seed = nn.Parameter(torch.zeros(width))
        self.blocks = nn.ModuleList(PropagationBlock(width, heads, dropout)
                                    for _ in range(depth))
        self.var_gate = nn.ModuleList(nn.Sequential(
            nn.Linear(width * 2, width), nn.Sigmoid()) for _ in range(depth))
        self.readout = nn.Sequential(nn.LayerNorm(width * 2),
                                     nn.Linear(width * 2, latent))
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def _tokens(self, x, ids, seed):
        values = torch.gather(x, 1, ids)
        genes = self.gene(ids) + self.expr(values.unsqueeze(-1))
        return torch.cat((seed.unsqueeze(1), genes), 1)

    def forward(self, x, pert_ids, controls, weights=None, return_layers=False):
        """x [B,G], controls [B,K,G], pert_ids [B], optional weights [B,K]."""
        if controls.ndim != 3 or x.shape != (controls.size(0), controls.size(2)):
            raise ValueError("control candidates must have shape [B,K,G]")
        if controls.size(1) < 2:
            raise ValueError("at least two matched controls required")
        if pert_ids.min() < 0 or pert_ids.max() >= self.candidate_ids.size(0):
            raise ValueError("perturbation ID outside candidate table")
        batch, k, _ = controls.shape
        ids = self.candidate_ids[pert_ids]
        if weights is None:
            weights = x.new_full((batch, k), 1 / k)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)

        z_base = self.base.cntr_model(x)[0]
        z_graph = self.base.pert_model()[pert_ids]
        pos_seed = self.seed(z_graph)
        null_seed = self.null_seed.expand_as(pos_seed)
        # First entry is the deterministic matched-control mean. Paired
        # positive/null trajectories share every weight and each control cell.
        main = self._tokens(x, ids, pos_seed)
        flat_ids = ids[:, None].expand(-1, k, -1).reshape(batch * k, -1)
        cells = controls.reshape(batch * k, -1)
        pos = self._tokens(cells, flat_ids,
                           pos_seed[:, None].expand(-1, k, -1).reshape(batch * k, -1))
        neg = self._tokens(cells, flat_ids,
                           null_seed[:, None].expand(-1, k, -1).reshape(batch * k, -1))
        layers = []
        for layer_no, (block, gate) in enumerate(zip(self.blocks, self.var_gate)):
            # After the first layer, gene queries cannot read the seed
            # directly. Its signal travels through previous gene states.
            mask = None
            if layer_no:
                size = ids.size(1) + 1
                mask = torch.zeros(size, size, dtype=torch.bool, device=x.device)
                mask[1:, 0] = True
            main = block(main, mask)
            pos = block(pos, mask)
            neg = block(neg, mask)
            response = (pos - neg).reshape(batch, k, ids.size(1) + 1, -1)
            mean = (weights[:, :, None, None] * response).sum(1)
            variance = (weights[:, :, None, None] *
                        (response - mean[:, None]).square()).sum(1)
            # Layer-local soft routing. Variance is a feature, not a calibrated
            # confidence interval. No hard top-k discards genes mid-training.
            reliability = gate(torch.cat((mean, torch.log1p(variance)), -1))
            main = main + reliability * mean
            layers.append((mean, variance))
        h = main[:, 1:]
        signal = layers[-1][0][:, 1:].norm(dim=-1)
        attention = F.softmax(signal, dim=1).unsqueeze(-1)
        pooled = (attention * h).sum(1)
        delta = self.readout(torch.cat((main[:, 0], pooled), -1))
        # Zero initialization exactly preserves the original prediction at
        # initialization while allowing gradients to reach the new branch.
        z = z_base + z_graph + self.alpha * delta
        prediction = self.base.decoder(torch.cat(
            (z, x[:, self.base.output_dim:]), dim=-1))
        if self.base.no_basal_model:
            prediction = x[:, :self.base.output_dim] + prediction
        return (prediction, layers) if return_layers else prediction
