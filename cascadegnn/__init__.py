"""cascadegnn: physics-informed GNNs for cascading-failure severity on the PowerGraph benchmark.

Modules
-------
matpower  : reader for the MATPOWER case files shipped in ``cascadegnn/grids``.
physics   : DC power-flow utilities (pre- and post-outage line flows, islanding).
data      : the ``PowerGraphCascades`` dataset (raw .mat -> PyG graphs + physics features).
splits    : random and grouped-by-outage k-fold splits.
models    : baseline graph regressors (MLP, GCN, GAT, GINE, Transformer).
metrics   : regression / severity metrics, including the benchmark's per-batch R^2.
train     : training loop and experiment CLI.
summarise : aggregate experiment results into tables.
"""
