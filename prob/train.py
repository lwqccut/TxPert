"""Run from repository root with python -m prob.train."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .model import MIN_K, ProbTxPert, corr, objective


def select(x, k, seed):
    if not MIN_K <= k <= len(x):
        raise ValueError("need MIN_K <= k <= number of matched controls")
    z = PCA(
        n_components=min(32, len(x) - 1, x.shape[1]), random_state=seed
    ).fit_transform(x)
    km = KMeans(k, n_init=10, random_state=seed).fit(z)
    reps, sizes = [], []
    for i, c in enumerate(km.cluster_centers_):
        ix = np.flatnonzero(km.labels_ == i)
        if not len(ix):
            raise ValueError("empty cluster, reduce k")
        reps.append(ix[np.argmin(((z[ix] - c) ** 2).sum(1))])
        sizes.append(len(ix))
    return x[reps], np.array(sizes, dtype=np.float32) / len(x)


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)


def prepare(dm, k, seed):
    ctrl, tr = dm.control_data_train, dm.treatment_data
    bank = {}
    for batch, ix in ctrl.obs.groupby("batch", observed=True).indices.items():
        x = dense(ctrl.X[ix])
        bank[batch] = (x.mean(0), *select(x, k, seed)) if k else (x.mean(0),)
    groups = {s: {} for s in ("train", "val", "test")}
    split = {}
    for s in groups:
        for key in dm.condition_group[s]:
            if key == "ctrl":
                continue
            if key in split:
                raise ValueError("overlapping splits")
            split[key] = s
    for (name, batch), ix in tr.obs.groupby(
        ["condition", "batch"], observed=True
    ).indices.items():
        if name not in split:
            continue
        ids = [dm.pert2id[g] for g in name.split("+") if g != "ctrl"]
        if len(ids) != 1 or batch not in bank:
            raise ValueError((name, batch))
        groups[split[name]].setdefault(ids[0], []).append((batch, ix))
    if sum(map(len, groups.values())) != len(split):
        raise ValueError("missing or duplicate single perturbations in official split")
    return bank, groups


def run_epoch(net, data, bank, groups, args, opt=None):  # noqa: PLR0913, PLR0917
    train = opt is not None
    net.train(train)
    device = next(net.parameters()).device
    keys = sorted(groups)
    if train:
        random.shuffle(keys)
    scores, errors, pred = [], [], []
    for start in range(0, len(keys), args.conditions):
        ids = keys[start : start + args.conditions]
        if train and len(ids) == 1:
            ids.append(keys[0])
        rows, targets, owner, counts = [], [], [], []
        for j, p in enumerate(ids):
            pairs = groups[p]
            if train:
                pairs = random.choices(
                    pairs, weights=[len(ix) for _, ix in pairs], k=args.draws
                )
            for batch, ix in pairs:
                rows.append(bank[batch])
                targets.append(dense(data[ix]).mean(0))
                counts.append(1 if train else len(ix))
                owner.append(j)
        x, *extra = [
            torch.as_tensor(np.stack(a), device=device) for a in zip(*rows, strict=True)
        ]
        ii = torch.tensor(owner, device=device)
        pids = torch.tensor(ids, device=device)[ii]
        w = x.new_tensor(counts)
        w = w / w.new_zeros(len(ids)).index_add_(0, ii, w)[ii]

        def reduce(a, ids=ids, ii=ii, w=w):
            return a.new_zeros(len(ids), a.shape[1]).index_add_(0, ii, a * w[:, None])

        with torch.set_grad_enabled(train):
            if train:
                opt.zero_grad(set_to_none=True)
                y = net(x, pids, *extra)
            else:
                y = torch.cat(
                    [
                        net(x[s], pids[s], *(a[s] for a in extra))
                        for s in (
                            slice(i, i + args.micro)
                            for i in range(0, len(x), args.micro)
                        )
                    ]
                )
            y, t, c = reduce(y), reduce(x.new_tensor(np.stack(targets))), reduce(x)
            if train:
                loss = objective(y, t, c, args.weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
        scores.extend(corr(y.detach() - c, t - c).tolist())
        errors.extend((y.detach() - t).square().mean(1).tolist())
        pred.extend(y.detach().cpu().numpy())
    return float(np.mean(scores)), float(np.mean(errors)), np.asarray(pred)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["base", "token", "prob", "jvp"], default="prob"
    )
    for name, value in dict(
        k=8,
        width=256,
        depth=4,
        heads=8,
        boundary=1,
        epochs=20,
        seed=1,
        conditions=2,
        draws=2,
        micro=2,
    ).items():
        parser.add_argument("--" + name, type=int, default=value)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--out", default="outputs/prob")
    parser.add_argument("--test", action="store_true")
    a = parser.parse_args()
    if min(a.epochs, a.micro, a.draws) < 1 or a.conditions <= 1:
        parser.error("invalid batch sizes or epochs")
    return a


def main():
    a = parse_args()
    from omegaconf import OmegaConf  # noqa: PLC0415

    from gspp.data.datamodule import PertDataModule  # noqa: PLC0415
    from gspp.data.graphmodule import GSPGraph  # noqa: PLC0415
    from gspp.models.txpert import TxPert  # noqa: PLC0415

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = OmegaConf.load("configs/config-exphormer.yaml")
    cfg.mode = "train"
    dm = PertDataModule(**OmegaConf.to_container(cfg.datamodule, resolve=True))
    dm.prepare_data()
    bank, groups = prepare(dm, a.k if a.mode in ("prob", "jvp") else 0, a.seed)
    print("Split sizes", {s: len(g) for s, g in groups.items()}, flush=True)
    graph = GSPGraph(pert2id=dm.pert2id, gene2id=dm.gene2id, **cfg.graph)
    kw = OmegaConf.to_container(cfg.model, resolve=True)
    kw.pop("model_type")
    kw.pop("slow_benchmark")
    base = TxPert(
        dm.input_dim,
        dm.output_dim,
        dm.adata_output_dim,
        graph,
        kw.pop("cntr_model"),
        kw.pop("pert_model"),
        device=dev,
        **kw,
    )
    genes = list(
        map(
            str,
            dm.adata.var["gene_name"]
            if "gene_name" in dm.adata.var
            else dm.adata.var_names,
        )
    )
    targets = [dm.id2pert[i] for i in range(len(dm.pert2id) - 1)]
    print("Shared expression/target IDs", len(set(genes) & set(targets)))
    if not set(genes) & set(targets):
        raise ValueError("Check expression gene symbols")
    net = ProbTxPert(
        base, genes, targets, a.width, a.heads, a.depth, a.boundary, a.mode
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    out = Path(a.out) / f"{a.mode}-{a.seed}"
    out.mkdir(exist_ok=False, parents=True)
    best = -float("inf")
    data = dm.treatment_data.X
    for epoch in range(a.epochs):
        train = run_epoch(net, data, bank, groups["train"], a, opt)
        val = run_epoch(net, data, bank, groups["val"], a)
        print(epoch, "train delta r / mse", train[:2], "val", val[:2], flush=True)
        if val[0] > best:
            best = val[0]
            torch.save(
                dict(
                    state=net.state_dict(),
                    args=vars(a),
                    genes=genes,
                    targets=targets,
                    epoch=epoch,
                    score=best,
                ),
                out / "best.pt",
            )
    if a.test:
        net.load_state_dict(
            torch.load(out / "best.pt", map_location="cpu", weights_only=True)["state"]
        )
        r, mse, y = run_epoch(net, data, bank, groups["test"], a)
        print("test delta r / mse", r, mse)
        np.savez_compressed(
            out / "test.npz",
            pred=y,
            genes=genes,
            conditions=[targets[i] for i in sorted(groups["test"])],
            r=r,
            mse=mse,
        )


if __name__ == "__main__":
    main()
