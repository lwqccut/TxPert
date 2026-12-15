from __future__ import annotations

from typing import Any

import numpy as np
import torch

from gspp.constants import CACHE_DIR, ObsmKey
from gspp.data.datamodule import PertDataModule
from gspp.utils import download_files_from_zenodo


def build_datamodule(config: dict[str, Any]) -> PertDataModule:
    """Load the original TxPert K562 cache and its official splits."""
    data_cfg = config.get("data", {})
    task_type = data_cfg.get("task_type", "K562_single_cell_line")
    cache_path = CACHE_DIR / task_type
    required = [
        cache_path / "de_adata_test.h5ad",
        cache_path / "splits" / "train_test_split.pkl",
        cache_path / "splits" / "subgroup.pkl",
    ]
    if not all(path.exists() for path in required):
        if not data_cfg.get("download_if_missing", True):
            missing = [str(path) for path in required if not path.exists()]
            raise FileNotFoundError(
                "Original TxPert cache is incomplete. Missing: " + ", ".join(missing)
            )
        if __import__("os").environ.get("TXPERT_SKIP_DOWNLOAD", "0") == "1":
            raise FileNotFoundError(
                "Original TxPert cache is missing and TXPERT_SKIP_DOWNLOAD=1. "
                "Unset it or populate the existing cache directory first."
            )
        download_files_from_zenodo(str(data_cfg.get("zenodo_record", "15420279")))

    datamodule = PertDataModule(
        batch_size=int(data_cfg.get("batch_size", 8)),
        match_cntr=bool(data_cfg.get("match_cntr", True)),
        avg_cntr=bool(data_cfg.get("avg_cntr", True)),
        embed_cntr=True,
        obsm_key=data_cfg.get("obsm_key", ObsmKey.RAW),
        task_type=task_type,
        mode="train",
        train_cell_types=data_cfg.get("train_cell_types"),
        val_cell_type=data_cfg.get("val_cell_type"),
        test_cell_type=data_cfg.get("test_cell_type"),
        suppress_cell_type_validation=bool(
            data_cfg.get("suppress_cell_type_validation", False)
        ),
    )
    # The original datamodule materializes full matrices as tensors. Keep them
    # on CPU and move only minibatches to the accelerator in the DYF loop.
    datamodule.device = "cpu"
    datamodule.prepare_data()
    datamodule.setup("fit")
    return datamodule


def build_vocab(datamodule: PertDataModule) -> dict[str, Any]:
    """Build stable token and feature mappings from TxPert metadata."""
    id2pert = {int(key): str(value) for key, value in datamodule.id2pert.items()}
    raw_ids = sorted(key for key in id2pert if key != -1)
    raw_to_token = {raw_id: token_id for token_id, raw_id in enumerate(raw_ids, start=1)}
    gene_names = [str(name) for name in datamodule.adata.var_names]
    gene_to_index = {name: index for index, name in enumerate(gene_names)}
    for index, name in enumerate(gene_names):
        gene_to_index.setdefault(name.upper(), index)
    return {
        "id2pert": id2pert,
        "raw_to_token": raw_to_token,
        "gene_names": gene_names,
        "gene_to_index": gene_to_index,
    }


def _raw_ids_from_value(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        values = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        values = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        values = [value]
    result: list[int] = []
    for item in values:
        if item is None:
            continue
        try:
            result.append(int(item))
        except (TypeError, ValueError):
            continue
    return result


def encode_perturbation_batch(
    raw_batch: Any,
    vocab: dict[str, Any],
    n_genes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert TxPert indices to DYF inputs; token 0 is control/padding.

    Source labels identify perturbation targets but do not encode KO/KD/OE
    direction or strength, so this adapter does not fabricate a mode label.
    """
    rows = [_raw_ids_from_value(value) for value in raw_batch]
    max_targets = max(
        1, max((sum(raw_id != -1 for raw_id in row) for row in rows), default=0)
    )
    id2pert = vocab["id2pert"]
    raw_to_token = vocab["raw_to_token"]
    gene_to_index = vocab["gene_to_index"]

    token_ids = torch.zeros((len(rows), max_targets), dtype=torch.long)
    target_mask = torch.zeros((len(rows), n_genes), dtype=torch.float32)
    group_ids = torch.zeros(len(rows), dtype=torch.long)

    for row_index, raw_ids in enumerate(rows):
        non_control = [raw_id for raw_id in raw_ids if raw_id != -1]
        tokens: list[int] = []
        target_indices: list[int] = []
        for raw_id in non_control:
            if raw_id not in raw_to_token:
                raise KeyError(
                    f"Perturbation index {raw_id} is absent from TxPert gene vocabulary"
                )
            tokens.append(raw_to_token[raw_id])
            symbol = id2pert.get(raw_id, "")
            feature_index = gene_to_index.get(
                symbol, gene_to_index.get(symbol.upper())
            )
            if feature_index is not None:
                target_indices.append(int(feature_index))
        if tokens:
            token_ids[row_index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            group_ids[row_index] = tokens[0]
        if target_indices:
            target_mask[row_index, target_indices] = 1.0

    return token_ids, target_mask, group_ids


def prepare_batch(batch: Any, vocab: dict[str, Any], device: torch.device):
    control = batch.control.to(device=device, dtype=torch.float32)
    target = batch.x.to(device=device, dtype=torch.float32)
    token_ids, target_mask, group_ids = encode_perturbation_batch(
        batch.pert_idxs, vocab, n_genes=control.shape[1]
    )
    return (
        control,
        target,
        token_ids.to(device),
        target_mask.to(device),
        group_ids.to(device),
    )


def control_row_to_numpy(adata, row_index: int = 0) -> np.ndarray:
    row = adata.X[row_index]
    if hasattr(row, "toarray"):
        row = row.toarray()
    return np.asarray(row, dtype=np.float32).reshape(-1)
