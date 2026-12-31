# ProbMer

An experimental TxPert extension for K562 unseen single-gene perturbation
prediction. The original Exphormer encodes the STRING graph. Its perturbation
embedding seeds a Transformer over a small pool of expression-gene tokens.
The original basal encoder, latent addition and output decoder are retained.

## Data and execution

Run at repository root in the original TxPert environment, with the original
K562 cache and splits already prepared:

```bash
python -m unittest probmer.test_model -v
python -m probmer.train --epochs 20 --pool 128 --k 4 --out outputs/probmer
```

The runner reads `cache/K562_single_cell_line/de_adata_test.h5ad` and the
original split files through `PertDataModule`. Outputs are saved in a new
seed-specific directory. It does not run test-split evaluation during
selection. Evaluate the best checkpoint with the original official evaluator
before claiming improvements.

## Model details

For each perturbation, expression-gene candidates include the target (if
measured), STRING neighbors (if measured), and genes with the largest control
variance. Only control expression and graph topology are used to construct
this fixed pool. Every layer permits attention among all pool members, so
connections need not exist in STRING. This version learns layer-specific soft
propagation weights within the pool. The first layer reads the perturbation
seed. Later gene-token queries read only gene tokens, requiring propagation
through previous gene states. The pool does not expand between layers.

The matched-control mean follows the main trajectory. Each of K actual
matched controls follows paired trajectories through the same Transformer,
once seeded by the target graph embedding and once by a null seed.
Weighted differences between paired trajectories give a per-layer mean
response and variance. Variance gates the layer updates of the main
trajectory. The original decoder receives the basal embedding, graph
embedding, and a learned propagation residual. Its coefficient begins at
zero, so initial predictions agree with the original architecture.

This variance describes response variation over sampled control states. It
is not a calibrated predictive confidence interval. Transformer depth is a
computational propagation depth, not experimental time or proof of causal
gene regulation.

## Evaluation

Compare identical splits and seeds across original TxPert, perturbation
Transformer without variance, and ProbMer. Report Pearson Δ, MSE, runtime,
peak GPU memory, and per-layer response diagnostics. The runner uses grouped
condition means as its training target and metric. Its numbers are not
automatically identical to TxPert's official training and evaluation protocol.
This implementation has not been trained or benchmarked in this workspace.
