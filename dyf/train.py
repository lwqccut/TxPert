from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from gspp.data.data_utils import collate_fn
from .data import build_datamodule, build_vocab, prepare_batch
from .losses import group_balanced_mean, perturbation_loss
from .model import PerturbationResponseTransformer


ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def make_loader(dataset, batch_size: int, shuffle: bool, drop_last: bool, workers: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def evaluate(
    model: PerturbationResponseTransformer,
    loader: DataLoader,
    vocab: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    all_predictions, all_targets, all_groups = [], [], []
    for batch in loader:
        control, target, token_ids, target_mask, group_ids = prepare_batch(
            batch, vocab, device
        )
        prediction, _ = model(control, token_ids, target_mask)
        all_predictions.append(prediction.cpu())
        all_targets.append(target.cpu())
        all_groups.append(group_ids.cpu())

    if not all_predictions:
        raise RuntimeError("Evaluation dataloader is empty")

    prediction = torch.cat(all_predictions)
    target = torch.cat(all_targets)
    groups = torch.cat(all_groups)
    sample_mse = (prediction - target).pow(2).mean(dim=-1)
    sample_cosine = 1.0 - torch.nn.functional.cosine_similarity(
        prediction, target, dim=-1
    )
    metrics = {
        "mse": float(group_balanced_mean(sample_mse, groups)),
        "cosine_distance": float(group_balanced_mean(sample_cosine, groups)),
    }

    token_to_name = {
        int(token): vocab["id2pert"][int(raw)]
        for raw, token in vocab["raw_to_token"].items()
    }
    rows: list[dict[str, Any]] = []
    for group in torch.unique(groups).tolist():
        mask = groups == group
        pred_mean = prediction[mask].mean(dim=0)
        target_mean = target[mask].mean(dim=0)
        rows.append(
            {
                "perturbation": "ctrl" if group == 0 else token_to_name.get(group, str(group)),
                "n_cells": int(mask.sum()),
                "mean_expression_mse": float((pred_mean - target_mean).pow(2).mean()),
            }
        )
    return metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DYF inside the TxPert repository"
    )
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.yaml"))
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.device is not None:
        config["training"]["device"] = args.device

    set_seed(int(config.get("seed", 17)))
    device = choose_device(config["training"].get("device", "auto"))
    datamodule = build_datamodule(config)
    vocab = build_vocab(datamodule)

    batch_size = int(config["data"].get("batch_size", 8))
    workers = int(config["training"].get("num_workers", 0))
    train_loader = make_loader(
        datamodule.train_data, batch_size, shuffle=True, drop_last=True, workers=workers
    )
    val_loader = make_loader(
        datamodule.val_data, batch_size, shuffle=False, drop_last=False, workers=workers
    )
    test_loader = make_loader(
        datamodule.test_data, batch_size, shuffle=False, drop_last=False, workers=workers
    )

    model_config = dict(config.get("model", {}))
    model = PerturbationResponseTransformer(
        n_genes=int(datamodule.adata_output_dim),
        n_perturbations=len(vocab["raw_to_token"]) + 1,
        **model_config,
    ).to(device)

    training = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 3e-4)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    output_dir = (ROOT / training.get("output_dir", "dyf/outputs")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    history: list[dict[str, float]] = []
    best_val = float("inf")
    patience = int(training.get("patience", 8))
    epochs_without_improvement = 0

    for epoch in range(1, int(training.get("epochs", 40)) + 1):
        model.train()
        train_logs: list[dict[str, float]] = []
        progress = tqdm(train_loader, desc=f"DYF epoch {epoch}", leave=False)
        for batch in progress:
            control, target, token_ids, target_mask, group_ids = prepare_batch(
                batch, vocab, device
            )
            optimizer.zero_grad(set_to_none=True)
            prediction, aux = model(control, token_ids, target_mask)
            loss, logs = perturbation_loss(
                prediction,
                target,
                group_ids,
                aux,
                cosine_weight=float(training.get("cosine_weight", 0.1)),
                response_l1_weight=float(training.get("response_l1_weight", 1e-5)),
                transition_weight=float(training.get("transition_weight", 1e-4)),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training.get("gradient_clip", 1.0))
            )
            optimizer.step()
            train_logs.append({key: float(value) for key, value in logs.items()})
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

        val_metrics, _ = evaluate(model, val_loader, vocab, device)
        scheduler.step(val_metrics["mse"])
        train_mean = (
            {
                key: float(np.mean([row[key] for row in train_logs]))
                for key in train_logs[0]
            }
            if train_logs
            else {}
        )
        record = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_mean.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "n_genes": int(datamodule.adata_output_dim),
            "n_perturbations": len(vocab["raw_to_token"]) + 1,
            "vocab": {
                "id2pert": {str(k): v for k, v in vocab["id2pert"].items()},
                "raw_to_token": {
                    str(k): int(v) for k, v in vocab["raw_to_token"].items()
                },
                "gene_names": vocab["gene_names"],
            },
            "config": config,
            "epoch": epoch,
            "val_metrics": val_metrics,
        }
        torch.save(checkpoint, last_path)

        if val_metrics["mse"] < best_val:
            best_val = val_metrics["mse"]
            epochs_without_improvement = 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch}; best validation MSE={best_val:.6f}"
            )
            break

    with open(output_dir / "history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2, ensure_ascii=False)

    best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_metrics, test_rows = evaluate(model, test_loader, vocab, device)
    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(
            {"overall": test_metrics, "per_perturbation": test_rows},
            handle,
            indent=2,
        )
    print("Test metrics:", json.dumps(test_metrics))
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
