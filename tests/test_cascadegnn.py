"""Unit tests for physics utilities, splits, metrics, and GNN models."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from cascadegnn.cascade_model import CASCADE_VARIANTS, CascadeGNN, cascade_loss, direction_invariant
from cascadegnn.data import EDGE_COLS, GLOBAL_COLS, NODE_COLS, feature_columns
from cascadegnn.matpower import load_case
from cascadegnn.metrics import regression_report
from cascadegnn.models import MODELS, GraphRegressor
from cascadegnn.physics import island_labels, outage_features, ptdf
from cascadegnn.splits import grouped_kfold, random_split


def _dummy_batch(n_graphs: int = 3, n_nodes: int = 6, n_edges: int = 16) -> Batch:
    graphs = []
    for g in range(n_graphs):
        src = torch.randint(0, n_nodes, (n_edges // 2,))
        dst = torch.randint(0, n_nodes, (n_edges // 2,))
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
        ea = torch.randn(n_edges // 2, len(EDGE_COLS))
        ea_rev = ea.clone()
        ea_rev[:, EDGE_COLS.index("f_post")] *= -1
        edge_attr = torch.cat([ea, ea_rev], dim=0)
        mask = torch.zeros(n_edges, dtype=torch.float32)
        mask[0] = 1.0
        mask[n_edges // 2] = 1.0
        graphs.append(
            Data(
                x=torch.randn(n_nodes, len(NODE_COLS)),
                edge_index=edge_index,
                edge_attr=edge_attr,
                edge_mask=mask,
                u=torch.randn(1, len(GLOBAL_COLS)),
                y=torch.tensor([0.0 if g % 2 == 0 else 0.5], dtype=torch.float32),
            )
        )
    return Batch.from_data_list(graphs)


def test_matpower_cases_load():
    for grid, expected_buses in [("ieee24", 24), ("ieee39", 39), ("ieee118", 118)]:
        case = load_case(grid)
        assert case.n_bus == expected_buses
        assert len(case.f_bus) == len(case.t_bus) == len(case.x)


def test_ptdf_and_outage_features_shapes_and_islanding():
    # 4-bus ring with one bridge-like split: removing (0,1) and (2,3) islands {0,3} vs {1,2}
    f_bus = np.array([0, 1, 2, 3])
    t_bus = np.array([1, 2, 3, 0])
    x = np.ones(4) * 0.1
    M_pre, labels_pre = ptdf(4, f_bus, t_bus, x, ref_bus=0)
    assert M_pre.shape == (4, 4)
    assert len(np.unique(labels_pre)) == 1

    alive = np.array([False, True, False, True])
    M_post, labels_post = ptdf(4, f_bus[alive], t_bus[alive], x[alive], ref_bus=0)
    assert len(np.unique(labels_post)) == 2
    assert set(island_labels(4, f_bus[alive], t_bus[alive])) == {0, 1}

    p = np.array([1.0, -0.5, -0.5, 0.0])
    edge, node, glob = outage_features(p, M_pre, M_post, alive, labels_post, np.ones(4))
    assert edge.shape == (2, 4)
    assert node.shape == (4, 2)
    assert glob.shape == (5,)


def test_direction_invariant_symmetry():
    batch = _dummy_batch(n_graphs=1, n_nodes=4, n_edges=8)
    sym = direction_invariant(batch.edge_attr)
    half = sym.size(0) // 2
    assert torch.allclose(sym[:half], sym[half:])


def test_baselines_and_cascade_variants_forward_and_loss():
    batch = _dummy_batch()
    node_cols, edge_cols = feature_columns("phys")

    for kind in MODELS:
        model = GraphRegressor(kind, node_cols, edge_cols, hidden=16, layers=2)
        pred = model(batch)
        assert pred.shape == (batch.num_graphs,)

    for name, kwargs in CASCADE_VARIANTS.items():
        model = CascadeGNN(node_cols, edge_cols, hidden=16, layers=2, **kwargs)
        out = model(batch)
        assert out["pred"].shape == (batch.num_graphs,)
        loss = cascade_loss(out, batch.y, batch.edge_mask)
        assert torch.isfinite(loss)
        loss.backward()


def test_grouped_kfold_has_no_group_leakage():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 10)
    y = rng.uniform(0, 1, size=len(groups)) * (rng.random(len(groups)) > 0.7)
    tr, va, te = grouped_kfold(groups, y, fold=0, n_folds=5)
    assert len(set(groups[tr]) & set(groups[te])) == 0
    assert len(set(groups[va]) & set(groups[te])) == 0
    assert len(set(groups[tr]) & set(groups[va])) == 0

    r_tr, r_va, r_te = random_split(len(groups), seed=0)
    assert len(r_tr) + len(r_va) + len(r_te) == len(groups)


def test_regression_report_keys():
    y = np.array([0.0] * 8 + [0.2, 0.8])
    p = np.array([0.01] * 8 + [0.18, 0.75])
    rep = regression_report(y, p, pos_threshold=0.05, severe_threshold=0.5, batch_size=5)
    for key in ["r2", "r2_batch_mean", "mae", "rmse", "bal_acc_lost", "severe_recall", "severe_ap"]:
        assert key in rep
        assert np.isfinite(rep[key])
