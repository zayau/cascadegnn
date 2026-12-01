"""Baseline graph-level regressors.

The four message-passing baselines mirror the PowerGraph benchmark (GCN, GAT, GIN with edge
features, graph Transformer): node encoder -> L message-passing layers -> graph readout -> MLP
head. ``mlp`` is a no-message-passing control that encodes nodes and edges independently and
pools them, so it sees the same features as the GNNs but none of the graph structure.

Every model selects its input columns from the stored feature matrices (see
``data.FEATURE_SETS``), which lets one cached dataset serve all feature ablations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import (GATConv, GCNConv, GINEConv, TransformerConv,
                                global_add_pool, global_max_pool, global_mean_pool)

READOUTS = {
    "max": [global_max_pool],
    "mean": [global_mean_pool],
    "sum": [global_add_pool],
    "maxsum": [global_max_pool, global_add_pool],
}
MODELS = ("mlp", "gcn", "gat", "gine", "transformer")


def _conv(kind: str, hidden: int, edge_dim: int, heads: int) -> nn.Module:
    """One message-passing layer mapping ``hidden`` -> ``hidden`` channels."""
    if kind == "gcn":            # isotropic, ignores edge features (as in the benchmark)
        return GCNConv(hidden, hidden)
    if kind == "gat":            # attention over neighbours, edge features enter the attention score
        return GATConv(hidden, hidden, heads=heads, concat=False, edge_dim=edge_dim)
    if kind == "gine":           # GIN with edge features added to messages
        mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        return GINEConv(mlp, edge_dim=edge_dim)
    if kind == "transformer":    # multi-head dot-product attention with edge features
        return TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim)
    raise ValueError(kind)


class GraphRegressor(nn.Module):
    """Graph-level regressor used for every baseline.

    Args:
        kind: one of ``MODELS``.
        node_cols, edge_cols: column indices of ``data.x`` / ``data.edge_attr`` to use.
        hidden: hidden width (benchmark: 32).
        layers: number of message-passing layers (benchmark: 3); for ``mlp`` the depth of the
            per-node MLP.
        readout: graph pooling, one of ``READOUTS`` (benchmark: max).
        dropout: dropout after every layer.
        heads: attention heads for ``gat`` / ``transformer``.
    """

    def __init__(self, kind: str, node_cols: list[int], edge_cols: list[int], hidden: int = 32,
                 layers: int = 3, readout: str = "max", dropout: float = 0.0, heads: int = 4):
        super().__init__()
        self.kind = kind
        self.register_buffer("node_cols", torch.tensor(node_cols, dtype=torch.long))
        self.register_buffer("edge_cols", torch.tensor(edge_cols, dtype=torch.long))
        self.node_in = nn.Linear(len(node_cols), hidden)
        if kind == "mlp":
            self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
            self.edge_enc = nn.Sequential(nn.Linear(len(edge_cols), hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        else:
            self.layers = nn.ModuleList([_conv(kind, hidden, len(edge_cols), heads) for _ in range(layers)])
        self.pools = READOUTS[readout]
        n_pooled = len(self.pools) * (2 if kind == "mlp" else 1)
        self.head = nn.Sequential(nn.Linear(n_pooled * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.act, self.drop = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, data) -> torch.Tensor:
        """Return one prediction per graph in the batch ([n_graphs])."""
        x = data.x[:, self.node_cols]
        ea = data.edge_attr[:, self.edge_cols]
        h = self.node_in(x)
        for layer in self.layers:
            if self.kind == "mlp":
                h = layer(h)
            elif self.kind == "gcn":
                h = layer(h, data.edge_index)
            else:
                h = layer(h, data.edge_index, ea)
            h = self.drop(self.act(h))
        pooled = [pool(h, data.batch) for pool in self.pools]
        if self.kind == "mlp":  # pool independently encoded edges as well (no message passing)
            e = self.edge_enc(ea)
            edge_batch = data.batch[data.edge_index[0]]
            pooled += [pool(e, edge_batch, size=data.num_graphs) for pool in self.pools]
        return self.head(torch.cat(pooled, dim=1)).squeeze(-1)
