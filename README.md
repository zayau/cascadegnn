# CascadeGNN: Physics-Informed Multi-Task GNNs for Cascading-Failure Severity

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
<a href="https://github.com/zayau/cascadegnn/actions/workflows/ci.yml"><img src="https://github.com/zayau/cascadegnn/actions/workflows/ci.yml/badge.svg" alt="CI"></a>

Predicting **demand not served (DNS)** and **cascading line trips** in power grids under unseen line-outage contingencies on the [PowerGraph](https://arxiv.org/abs/2402.02827) benchmark (IEEE-24, IEEE-39, IEEE-118).

<p align="center">
  <img src="figures/fig0_architecture.png" alt="CascadeGNN architecture" width="90%"/>
</p>

## Key Findings

1. **Benchmark edge features are pre-outage**: PowerGraph removes outaged lines from the graph but leaves _pre-outage_ flows on the remaining lines, so standard GNNs never observe how power reroutes after a contingency.
2. **Scale-free post-outage DC power flow**: Recovering physical line reactances (and ratings for IEEE-24/39) from [MATPOWER](https://matpower.org/) case files enables exact post-outage PTDF computation (median DC flow $R^2 = 0.9997$ on IEEE-24, $0.9999$ on IEEE-39, $0.988$ on IEEE-118). Scale-free post-outage features (`f_post`, `d_abs`, `log_ratio`, `load_post`, islanding flags, and grid-wide context) lift baseline GNNs from near-zero to strong accuracy on unseen outages.
3. **Random splits leak outage topologies**: PowerGraph's 85/5/10 random split reuses the same outage sets across up to 500 loading conditions, rewarding outage memorisation. Holding out whole outage sets via **severity-stratified grouped $k$-fold CV** reveals true generalisation.
4. **Multi-task line-trip supervision (`v2+context`)**: Jointly predicting which lines trip during the cascade alongside DNS improves both blackout severity prediction and line-level risk ranking (AUROC $> 0.99$ on IEEE-24 and IEEE-118) compared with loading-only heuristics.

## Results Summary (Unseen Outage Sets, 5-Fold Grouped CV)

| Grid         | Model                         | Features        |                              Global $R^2$ |                                 Severe AP |                     Trip AUROC |
| ------------ | ----------------------------- | --------------- | ----------------------------------------: | ----------------------------------------: | -----------------------------: |
| **IEEE-24**  | GINE                          | `base`          |                        $-0.003 \pm 0.223$ |                         $0.236 \pm 0.283$ |                              — |
| **IEEE-24**  | GINE                          | `phys`          |                         $0.490 \pm 0.193$ |                         $0.579 \pm 0.223$ |                              — |
| **IEEE-24**  | Transformer                   | `phys`          |                         $0.400 \pm 0.195$ |                         $0.475 \pm 0.241$ |                              — |
| **IEEE-24**  | **CascadeGNN (`v2+context`)** | `phys`          |                     **$0.548 \pm 0.123$** |                     **$0.647 \pm 0.123$** |          **$0.995 \pm 0.002$** |
| **IEEE-39**  | Transformer                   | `base`          |                         $0.429 \pm 0.165$ |                         $0.331 \pm 0.389$ |                              — |
| **IEEE-39**  | Transformer                   | `phys`          |                     **$0.446 \pm 0.270$** |                         $0.383 \pm 0.460$ |                              — |
| **IEEE-39**  | **CascadeGNN (`v2+context`)** | `phys`          |                         $0.379 \pm 0.144$ |                     **$0.382 \pm 0.407$** |          **$0.927 \pm 0.062$** |
| **IEEE-118** | Transformer                   | `phys`          |                         $0.783 \pm 0.169$ |                         $0.798 \pm 0.133$ |                              — |
| **IEEE-118** | **CascadeGNN (`v2+context`)** | `base` / `phys` | **$0.801 \pm 0.094$** / $0.739 \pm 0.194$ | **$0.859 \pm 0.108$** / $0.794 \pm 0.179$ | **$0.999 \pm 0.001$** (`phys`) |

<p align="center">
  <img src="figures/fig10_ablation.png" alt="IEEE-24 ablation results" width="48%"/>
  <img src="figures/fig11_trip_pr_curve.png" alt="Line-trip precision-recall curve" width="48%"/>
</p>

## Installation

```bash
git clone https://github.com/zayau/cascadegnn.git
cd cascadegnn

python3.12 -m venv .venv   # Python 3.11 or 3.12 recommended (PyTorch/PyG wheels)
source .venv/bin/activate
pip install -e ".[dev]"
```

Everything runs on CPU by default; pass `--device cuda` to train on GPU.

## Dataset Setup

1. Download `dataset_cascades.zip` (58 MB) from the [PowerGraph figshare record](https://figshare.com/articles/dataset/PowerGraph/22820534) (CC BY 4.0).
2. Unzip it under `data/powergraph/` so that `data/powergraph/dataset_cascades/<grid>/<grid>/raw/*.mat` exists.

Processed PyG graphs are built automatically on first run and cached in `data/powergraph/processed/<grid>/` (about 8 s for IEEE-24, 11 s for IEEE-39, and 54 s for IEEE-118):

```bash
python -c "from cascadegnn.data import PowerGraphCascades as D; print(D('data/powergraph', 'ieee24').meta)"
```

## Usage

### Training & Evaluation

```bash
# Baselines across benchmark ('base') vs physics ('phys') features on 5 unseen-outage folds
python -m cascadegnn.train --grid ieee24 --models mlp gcn gat gine transformer \
    --features base phys --split group --folds 0 1 2 3 4 --out results/ieee24/group_baselines.jsonl

# CascadeGNN ('v2+context') and ablations
python -m cascadegnn.train --grid ieee24 --models v2+context v2 v2+context-notrip v2+gate+context \
    --features phys --split group --folds 0 1 2 3 4 --seeds 0 1 2 --out results/ieee24/group_cascade.jsonl

# Benchmark random 85/5/10 split for comparison with published numbers
python -m cascadegnn.train --grid ieee24 --models gine --features base --split random --folds 0 1 2 \
    --out results/ieee24/random.jsonl

# Aggregate results into mean ± std tables
python -m cascadegnn.summarise "results/ieee24/*.jsonl" --csv results/ieee24/summary.csv
```

Completed runs in `--out` are skipped automatically on restart. Run `python -m cascadegnn.train -h` for all hyperparameters.

### Reproducing Figures

`figures.ipynb` generates all figures in `figures/` from the saved JSONL logs and dataset metadata:

```bash
pip install -e ".[notebooks]"
jupyter nbconvert --to notebook --execute figures.ipynb --output figures.ipynb
```

### Running Tests

```bash
pytest -v
```

## Repository Structure

```text
cascadegnn/
├── cascadegnn/
│   ├── grids/             # MATPOWER case files (case24_ieee_rts.m, case39.m, case118.m)
│   ├── matpower.py        # MATPOWER parser and branch alignment with PowerGraph
│   ├── physics.py         # DC power flow (PTDF), island detection, scale-free outage features
│   ├── data.py            # PowerGraphCascades PyG dataset and feature sets
│   ├── splits.py          # Random split and severity-stratified grouped k-fold CV
│   ├── models.py          # Baseline models (MLP, GCN, GAT, GINE, Graph Transformer)
│   ├── cascade_model.py   # CascadeGNN, PhysicsGate, LineTripHead, GridReadout, ablations
│   ├── metrics.py         # Global R², per-batch R², MAE, severe-event AP/recall
│   ├── train.py           # Training loop with early stopping and experiment CLI
│   ├── summarise.py       # Mean ± std summary aggregator
│   └── viz.py             # Plotting and grid visualisation helpers
├── figures/               # Generated figures (PNG & PDF)
├── results/               # Saved experiment logs (JSONL) and summary CSVs
├── tests/                 # Unit tests for physics, splits, metrics, and models
├── figures.ipynb          # Reproducible figure and table generation notebook
├── pyproject.toml         # Package configuration and CLI entrypoints
└── requirements.txt       # Runtime dependencies
```

## Attribution & License

- Code in this repository is released under the [MIT License](LICENSE).
- **PowerGraph Dataset**: Varbella et al., _PowerGraph: A power grid benchmark dataset for graph neural networks_, NeurIPS 2024 Datasets & Benchmarks (CC BY 4.0).
- **Grid Parameters**: MATPOWER case files `case24_ieee_rts.m`, `case39.m`, and `case118.m` (BSD-3-Clause), © Power Systems Engineering Research Center (PSERC).
