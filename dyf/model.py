from __future__ import annotations

from typing import Any

import torch
from torch import nn


class ResponsePropagationBlock(nn.Module):
    """One latent response-propagation step.

    Gene information is compressed into learned interaction slots and then
    broadcast back to gene-level response states. Factorized attention avoids
    a dense G x G attention matrix for 5,000-gene inputs.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_latents: int,
        dropout: float,
        ffn_multiplier: int = 4,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.latent_slots = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)
        self.source_norm = nn.LayerNorm(d_model)
        self.collect_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.slot_norm = nn.LayerNorm(d_model)
        self.gene_query_norm = nn.LayerNorm(d_model)
        self.broadcast_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        joint_dim = d_model * 3
        hidden_dim = d_model * ffn_multiplier
        self.response_mlp = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Linear(joint_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.response_gate = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Linear(joint_dim, d_model),
            nn.Sigmoid(),
        )
        self.response_out_norm = nn.LayerNorm(d_model)

        self.state_mlp = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Linear(joint_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.state_out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        cell_state: torch.Tensor,
        response_state: torch.Tensor,
        intervention: torch.Tensor,
        active: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        batch_size, n_genes, _ = cell_state.shape
        condition = intervention.unsqueeze(1).expand(-1, n_genes, -1)
        active_bool = active.view(batch_size, 1, 1).bool()

        # Collect information from all genes into a compact latent interaction set.
        source = self.source_norm(cell_state + response_state + condition)
        slots = self.latent_slots.expand(batch_size, -1, -1)
        collected, slot_to_gene = self.collect_attention(
            query=slots,
            key=source,
            value=source,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        slots = self.slot_norm(slots + collected)

        # Broadcast the latent interaction back to each gene.
        gene_queries = self.gene_query_norm(cell_state + response_state + condition)
        message, gene_to_slot = self.broadcast_attention(
            query=gene_queries,
            key=slots,
            value=slots,
            need_weights=return_attention,
            average_attn_weights=True,
        )

        joint = torch.cat([cell_state, response_state, condition], dim=-1)
        response_delta = self.response_gate(joint) * (
            message + self.response_mlp(joint)
        )
        response_candidate = self.response_out_norm(response_state + response_delta)
        next_response = torch.where(active_bool, response_candidate, response_state)

        next_joint = torch.cat([cell_state, next_response, condition], dim=-1)
        state_delta = self.state_mlp(next_joint)
        state_candidate = self.state_out_norm(cell_state + state_delta)
        next_cell = torch.where(active_bool, state_candidate, cell_state)

        aux: dict[str, torch.Tensor] = {
            "response_l1": next_response.abs().mean(),
            "transition_l2": (
                (next_response - response_state).pow(2).mean()
                + (next_cell - cell_state).pow(2).mean()
            ),
        }
        if return_attention:
            # Shapes: [B, G, K] and [B, K, G], averaged over heads.
            aux["gene_to_slot_attention"] = gene_to_slot
            aux["slot_to_gene_attention"] = slot_to_gene
        return next_cell, next_response, aux


class PerturbationResponseTransformer(nn.Module):
    """Learn latent layer-wise perturbation responses from endpoint data.

    The intervention embedding is computed once per forward pass and reused
    unchanged by every block. Cell and gene-wise response states evolve across
    blocks. A shared readout maps every layer into the same expression space.
    """

    def __init__(
        self,
        n_genes: int,
        n_perturbations: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        n_latents: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_genes <= 0 or n_perturbations < 1:
            raise ValueError("n_genes must be positive and n_perturbations >= 1")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_genes = n_genes
        self.n_perturbations = n_perturbations
        self.d_model = d_model

        self.gene_embedding = nn.Embedding(n_genes, d_model)
        self.expression_projection = nn.Linear(1, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        # Index 0 is reserved for control/padding and remains a zero embedding.
        self.intervention_embedding = nn.Embedding(
            n_perturbations, d_model, padding_idx=0
        )
        self.intervention_norm = nn.LayerNorm(d_model)
        self.response_seed = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh())

        self.blocks = nn.ModuleList(
            [
                ResponsePropagationBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_latents=n_latents,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

        # Shared across layers: intermediate readouts share one gene-expression
        # coordinate system rather than using unrelated layer-specific decoders.
        self.shared_readout = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.gene_embedding.weight, std=0.02)
        with torch.no_grad():
            self.intervention_embedding.weight[0].zero_()

    def forward(
        self,
        control_expression: torch.Tensor,
        perturbation_token_ids: torch.Tensor,
        target_gene_mask: torch.Tensor,
        return_intermediates: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if control_expression.ndim != 2:
            raise ValueError("control_expression must have shape [batch, genes]")
        if control_expression.shape[1] != self.n_genes:
            raise ValueError(
                f"Expected {self.n_genes} genes, got {control_expression.shape[1]}"
            )
        if perturbation_token_ids.ndim != 2:
            raise ValueError("perturbation_token_ids must have shape [batch, n_targets]")
        if target_gene_mask.shape != control_expression.shape:
            raise ValueError("target_gene_mask must have shape [batch, genes]")

        batch_size, n_genes = control_expression.shape
        valid_tokens = perturbation_token_ids.ne(0)
        token_embeddings = self.intervention_embedding(perturbation_token_ids)
        token_weights = valid_tokens.unsqueeze(-1).to(token_embeddings.dtype)
        intervention = (token_embeddings * token_weights).sum(dim=1) / token_weights.sum(
            dim=1
        ).clamp_min(1.0)
        intervention = self.intervention_norm(intervention)

        active = valid_tokens.any(dim=1).to(control_expression.dtype)
        intervention = intervention * active.unsqueeze(-1)
        active_3d = active.view(batch_size, 1, 1)

        gene_ids = torch.arange(n_genes, device=control_expression.device)
        gene_identity = self.gene_embedding(gene_ids).unsqueeze(0)
        expression_features = self.expression_projection(
            control_expression.unsqueeze(-1)
        )
        cell_state = self.input_norm(gene_identity + expression_features)

        seed = self.response_seed(intervention).unsqueeze(1)
        response_state = target_gene_mask.unsqueeze(-1).to(cell_state.dtype) * seed
        response_state = response_state * active_3d

        layer_deltas: list[torch.Tensor] = []
        response_states: list[torch.Tensor] = []
        cell_states: list[torch.Tensor] = []
        gene_to_slot_maps: list[torch.Tensor] = []
        slot_to_gene_maps: list[torch.Tensor] = []
        response_l1_terms: list[torch.Tensor] = []
        transition_terms: list[torch.Tensor] = []

        for block in self.blocks:
            cell_state, response_state, block_aux = block(
                cell_state,
                response_state,
                intervention,
                active_3d,
                return_attention=return_intermediates,
            )
            delta = self.shared_readout(
                torch.cat([cell_state, response_state], dim=-1)
            ).squeeze(-1)
            delta = delta * active.unsqueeze(-1)
            layer_deltas.append(delta)
            response_l1_terms.append(block_aux["response_l1"])
            transition_terms.append(block_aux["transition_l2"])

            if return_intermediates:
                response_states.append(response_state)
                cell_states.append(cell_state)
                gene_to_slot_maps.append(block_aux["gene_to_slot_attention"])
                slot_to_gene_maps.append(block_aux["slot_to_gene_attention"])

        prediction = control_expression + layer_deltas[-1]
        aux: dict[str, Any] = {
            "response_l1": torch.stack(response_l1_terms).mean(),
            "transition_l2": torch.stack(transition_terms).mean(),
        }
        if return_intermediates:
            aux.update(
                {
                    "response_states": torch.stack(response_states, dim=1),
                    "cell_states": torch.stack(cell_states, dim=1),
                    "layer_deltas": torch.stack(layer_deltas, dim=1),
                    "gene_to_slot_attention": torch.stack(gene_to_slot_maps, dim=1),
                    "slot_to_gene_attention": torch.stack(slot_to_gene_maps, dim=1),
                }
            )
        return prediction, aux
