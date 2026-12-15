import torch

from dyf.model import PerturbationResponseTransformer


def test_forward_shapes_and_control_identity():
    torch.manual_seed(3)
    model = PerturbationResponseTransformer(
        n_genes=23,
        n_perturbations=8,
        d_model=16,
        n_layers=3,
        n_heads=4,
        n_latents=5,
        dropout=0.0,
    )
    control = torch.rand(2, 23)
    perturbation_ids = torch.tensor([[2], [0]])
    target_mask = torch.zeros(2, 23)
    target_mask[0, 4] = 1.0

    prediction, aux = model(
        control, perturbation_ids, target_mask, return_intermediates=True
    )

    assert prediction.shape == control.shape
    assert aux["response_states"].shape == (2, 3, 23, 16)
    assert aux["cell_states"].shape == (2, 3, 23, 16)
    assert aux["layer_deltas"].shape == (2, 3, 23)
    assert aux["gene_to_slot_attention"].shape == (2, 3, 23, 5)
    assert aux["slot_to_gene_attention"].shape == (2, 3, 5, 23)
    assert torch.allclose(prediction[1], control[1], atol=1e-6)


def test_fixed_intervention_changes_response():
    torch.manual_seed(7)
    model = PerturbationResponseTransformer(
        n_genes=12,
        n_perturbations=5,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_latents=4,
        dropout=0.0,
    )
    control = torch.rand(1, 12)
    target_mask = torch.zeros(1, 12)
    target_mask[0, 3] = 1.0

    _, aux_a = model(
        control, torch.tensor([[1]]), target_mask, return_intermediates=True
    )
    _, aux_b = model(
        control, torch.tensor([[2]]), target_mask, return_intermediates=True
    )
    assert not torch.allclose(aux_a["response_states"], aux_b["response_states"])
