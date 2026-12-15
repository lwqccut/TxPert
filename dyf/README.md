# DYF — Layer-wise Perturbation Response Transformer

DYF is an additive model module inside the existing TxPert repository. It does
not create a new repository, duplicate the dataset, or modify the original TxPert
model implementation.

## Research design

DYF learns a latent perturbation-response process with three states:

- **Fixed intervention P**: a perturbation-target embedding computed once per
  forward pass and reused unchanged by every layer.
- **Cell state H[l]**: gene-level representations of the modeled cell state.
- **Response state R[l]**: gene-wise latent representations of the response
  associated with the intervention.

Each block updates the response state and then the cell state:

    R[l+1] = R[l] + F_l(H[l], R[l], P)
    H[l+1] = H[l] + G_l(H[l], R[l+1], P)

A shared expression readout maps every layer into the same gene-expression
coordinate system. The final layer predicts perturbed expression as a residual
from the matched control expression.

For scalability with 5,000 genes, gene interactions are factorized through a
small set of learned latent interaction slots. Each layer exposes gene-wise
response states, cell states, shared-readout expression deltas, gene-to-slot
attention, and slot-to-gene attention.

The attention maps describe learned information routing. They are not direct
measurements of causal gene regulation.

**Data limitation:** the original TxPert perturbation labels identify target
genes but do not, by themselves, identify KO/KD/OE direction or strength. DYF
therefore encodes target identity and does not invent an intervention mode.
Intermediate layers are latent model representations, not observed time points
or claims of a recovered biological trajectory.

## Data reuse

DYF imports the original gspp.data.datamodule.PertDataModule and uses the same
TxPert cache and split files:

    cache/K562_single_cell_line/de_adata_test.h5ad
    cache/K562_single_cell_line/splits/train_test_split.pkl
    cache/K562_single_cell_line/splits/subgroup.pkl

If those files are absent, the loader can invoke the same Zenodo record download
helper used by the original project (record 15420279). The data remain in the
original cache directory, which is already excluded from Git.

The default setup uses the original K562_single_cell_line task, raw expression
features, batch-matched averaged controls, and the official train/validation/test
perturbation split.

## Train

Run from the TxPert repository root:

    python -m dyf.train

Optional overrides:

    python -m dyf.train --epochs 2 --batch-size 4 --device cuda
    python -m dyf.train --config dyf/config.yaml

Checkpoints and metrics are written to dyf/outputs, which is ignored by Git.

## Export layer-wise representations

After training, export response states, cell states, shared-readout deltas, and
attention maps for a target perturbation:

    python -m dyf.explain --perturbation TP53

This uses a control cell from the existing K562 test-control pool and writes a
compressed NPZ plus metadata JSON under dyf/outputs/interpretability.

## Tests

Run from the repository root:

    python -m pytest dyf/tests -q

## Objective

The main objective is final-state supervision against the real perturbed
transcriptome. Small configurable response-sparsity and state-transition
regularizers are auxiliary priors; there is no fabricated intermediate-timepoint
supervision. Layer-wise interpretations are hypotheses about latent response
computation, not experimentally observed dynamics.
