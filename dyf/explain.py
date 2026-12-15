from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import build_datamodule, control_row_to_numpy
from .model import PerturbationResponseTransformer
from .train import choose_device, load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export DYF layer-wise response and attention representations"
    )
    parser.add_argument("--checkpoint", default="dyf/outputs/best.pt")
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.yaml"))
    )
    parser.add_argument(
        "--perturbation", required=True, help="Target gene symbol, e.g. TP53"
    )
    parser.add_argument("--control-index", type=int, default=0)
    parser.add_argument("--output", default="dyf/outputs/interpretability")
    args = parser.parse_args()

    config = load_config(args.config)
    device = choose_device(config["training"].get("device", "auto"))
    datamodule = build_datamodule(config)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_vocab = checkpoint["vocab"]
    raw_to_token = {
        int(key): int(value) for key, value in saved_vocab["raw_to_token"].items()
    }
    id2pert = {int(key): str(value) for key, value in saved_vocab["id2pert"].items()}
    symbol_to_raw = {
        symbol.upper(): raw for raw, symbol in id2pert.items() if raw != -1
    }
    symbol = args.perturbation.strip()
    if symbol.upper() not in symbol_to_raw:
        raise KeyError(
            f"Perturbation {symbol!r} is not in the TxPert perturbation vocabulary"
        )
    raw_id = symbol_to_raw[symbol.upper()]
    token_id = raw_to_token[raw_id]

    gene_names = list(saved_vocab["gene_names"])
    gene_to_index = {name: index for index, name in enumerate(gene_names)}
    gene_to_index.update({name.upper(): index for index, name in enumerate(gene_names)})
    target_mask = torch.zeros(
        (1, len(gene_names)), dtype=torch.float32, device=device
    )
    feature_index = gene_to_index.get(symbol, gene_to_index.get(symbol.upper()))
    if feature_index is not None:
        target_mask[0, feature_index] = 1.0

    control = control_row_to_numpy(datamodule.control_data_test, args.control_index)
    control_tensor = torch.from_numpy(control).unsqueeze(0).to(device)
    token_tensor = torch.tensor([[token_id]], dtype=torch.long, device=device)

    model = PerturbationResponseTransformer(
        n_genes=int(checkpoint["n_genes"]),
        n_perturbations=int(checkpoint["n_perturbations"]),
        **checkpoint["model_config"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        prediction, aux = model(
            control_tensor, token_tensor, target_mask, return_intermediates=True
        )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{symbol}_dyf_layers.npz"
    np.savez_compressed(
        output_path,
        gene_names=np.asarray(gene_names),
        response_states=aux["response_states"][0].cpu().numpy(),
        cell_states=aux["cell_states"][0].cpu().numpy(),
        layer_deltas=aux["layer_deltas"][0].cpu().numpy(),
        gene_to_slot_attention=aux["gene_to_slot_attention"][0].cpu().numpy(),
        slot_to_gene_attention=aux["slot_to_gene_attention"][0].cpu().numpy(),
        control_expression=control_tensor[0].cpu().numpy(),
        predicted_expression=prediction[0].cpu().numpy(),
    )
    metadata = {
        "perturbation": symbol,
        "raw_perturbation_id": raw_id,
        "token_id": token_id,
        "control_index": args.control_index,
        "interpretation_note": (
            "Layer-wise tensors are learned latent representations and model "
            "readouts, not experimentally observed intermediate time points. "
            "Attention maps describe latent information routing, not causal regulation."
        ),
        "output_file": str(output_path),
    }
    with open(
        output_dir / f"{symbol}_dyf_layers.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    print(f"Saved layer-wise representations to {output_path}")


if __name__ == "__main__":
    main()
