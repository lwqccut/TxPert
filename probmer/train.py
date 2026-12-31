"""Train ProbMer on TxPert's K562 unseen-single-perturbation split."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from gspp.data.datamodule import PertDataModule
from gspp.data.graphmodule import GSPGraph
from gspp.models.txpert import TxPert
from .model import ProbMer


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)


def prepare(dm, k, seed):
    """Use only real matched controls, with no perturbed-cell input leakage."""
    ctrl, tr = dm.control_data_train, dm.treatment_data
    rng = np.random.default_rng(seed)
    bank = {}
    for batch, ix in ctrl.obs.groupby("batch", observed=True).indices.items():
        x = dense(ctrl.X[ix])
        if len(x) < k:
            raise ValueError(f"batch {batch} contains fewer than {k} controls")
        reps = x[rng.choice(len(x), k, replace=False)]
        bank[batch] = (x.mean(0), reps)
    groups = {s: {} for s in ("train", "val", "test")}
    split = {}
    for s in groups:
        for key in dm.condition_group[s]:
            if key != "ctrl":
                if key in split:
                    raise ValueError("overlapping split conditions")
                split[key] = s
    for (name, batch), ix in tr.obs.groupby(["condition", "batch"], observed=True).indices.items():
        if name not in split:
            continue
        ids = [dm.pert2id[g] for g in name.split("+") if g != "ctrl"]
        if len(ids) == 1 and batch in bank:
            groups[split[name]].setdefault(ids[0], []).append((batch, ix))
    return bank, groups


def candidate_table(dm, graph, pool):
    """Build a fixed candidate pool from graph neighbors and control variability.

    Selection uses controls and graph only. Validation/test perturbation outcomes
    are never consulted. Unknown expression targets get an independent seed.
    """
    genes = list(map(str, dm.adata.var["gene_name"] if "gene_name" in dm.adata.var
                     else dm.adata.var_names))
    if len(set(genes)) != len(genes):
        raise ValueError("duplicate expression gene names")
    lookup = {g: i for i, g in enumerate(genes)}
    if pool > len(genes):
        raise ValueError("pool exceeds number of expression genes")
    expression = dense(dm.control_data_train.X)
    variable = np.argsort(-expression.var(0, dtype=np.float64), kind="stable")
    edge_index, _, _ = next(iter(graph.graph_dict.values()))
    neighbors = {}
    for src, dst in np.asarray(edge_index).T:
        neighbors.setdefault(int(src), set()).add(int(dst))
        neighbors.setdefault(int(dst), set()).add(int(src))
    table = []
    for p in range(len(dm.pert2id) - 1):
        names = [dm.id2pert[p]]
        names += [dm.id2pert[j] for j in sorted(neighbors.get(p, ()))
                  if j in dm.id2pert and j >= 0]
        ids = list(dict.fromkeys(lookup[g] for g in names if g in lookup))
        ids = (ids + [int(i) for i in variable if i not in set(ids)])[:pool]
        table.append(ids)
    return torch.tensor(table, dtype=torch.long), genes


def correlation(a, b):
    return torch.nn.functional.cosine_similarity(
        a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True), dim=-1)


def epoch(net, data, bank, groups, args, optimizer=None):
    train = optimizer is not None
    net.train(train)
    device = next(net.parameters()).device
    keys = list(groups)
    if train:
        random.shuffle(keys)
    scores, errors = [], []
    for start in range(0, len(keys), args.conditions):
        ids = keys[start:start + args.conditions]
        rows, cells, targets, owner, counts = [], [], [], [], []
        for j, p in enumerate(ids):
            pairs = groups[p]
            if train:
                pairs = random.choices(pairs, weights=[len(ix) for _, ix in pairs],
                                       k=args.draws)
            for batch, ix in pairs:
                x, c = bank[batch]
                rows.append(x)
                cells.append(c)
                targets.append(dense(data[ix]).mean(0))
                counts.append(1 if train else len(ix))
                owner.append(j)
        if not rows:
            continue
        x = torch.as_tensor(np.stack(rows), device=device)
        c = torch.as_tensor(np.stack(cells), device=device)
        target = torch.as_tensor(np.stack(targets), device=device)
        own = torch.as_tensor(owner, device=device)
        pids = torch.as_tensor(ids, device=device)[own]
        weight = x.new_tensor(counts)
        weight = weight / x.new_zeros(len(ids)).index_add_(0, own, weight)[own]

        def reduce(a):
            return a.new_zeros(len(ids), a.shape[1]).index_add_(
                0, own, a * weight[:, None])

        with torch.set_grad_enabled(train):
            if train:
                optimizer.zero_grad(set_to_none=True)
            predictions = []
            for offset in range(0, len(rows), args.micro):
                sl = slice(offset, offset + args.micro)
                predictions.append(net(x[sl], pids[sl], c[sl]))
            prediction = reduce(torch.cat(predictions))
            truth, basal = reduce(target), reduce(x)
            loss = torch.nn.functional.mse_loss(prediction, truth)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
        scores.extend(correlation(prediction.detach() - basal, truth - basal).tolist())
        errors.extend((prediction.detach() - truth).square().mean(-1).tolist())
    return float(np.mean(scores)), float(np.mean(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in dict(epochs=20, seed=1, pool=128, k=4, width=128,
                              heads=4, depth=3, conditions=2, draws=2,
                              micro=1).items():
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", default="outputs/probmer")
    a = parser.parse_args()
    if min(a.epochs, a.pool, a.k, a.conditions, a.draws, a.micro) < 1 or a.k < 2:
        parser.error("invalid nonpositive setting or k < 2")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = OmegaConf.load("configs/config-exphormer.yaml")
    cfg.mode = "train"
    dm = PertDataModule(**OmegaConf.to_container(cfg.datamodule, resolve=True))
    dm.prepare_data()
    bank, groups = prepare(dm, a.k, a.seed)
    graph = GSPGraph(pert2id=dm.pert2id, gene2id=dm.gene2id, **cfg.graph)
    ids, genes = candidate_table(dm, graph, a.pool)
    kw = OmegaConf.to_container(cfg.model, resolve=True)
    kw.pop("model_type")
    kw.pop("slow_benchmark")
    base = TxPert(dm.input_dim, dm.output_dim, dm.adata_output_dim, graph,
                  kw.pop("cntr_model"), kw.pop("pert_model"), device=device, **kw)
    net = ProbMer(base, len(genes), ids, width=a.width, heads=a.heads,
                  depth=a.depth).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=a.lr)
    out = Path(a.out) / str(a.seed)
    out.mkdir(parents=True, exist_ok=False)
    best = -float("inf")
    for step in range(a.epochs):
        tr = epoch(net, dm.treatment_data.X, bank, groups["train"], a, optimizer)
        va = epoch(net, dm.treatment_data.X, bank, groups["val"], a)
        print(step + 1, "train", tr, "val", va, "alpha", net.alpha.item(), flush=True)
        if np.isfinite(va[0]) and va[0] > best:
            best = va[0]
            torch.save({"state": net.state_dict(), "args": vars(a),
                        "genes": genes, "score": best}, out / "best.pt")


if __name__ == "__main__":
    main()
