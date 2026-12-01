"""DC power-flow utilities used to derive physics-informed features.

Under the DC approximation the active-power flow on branch (i, j) is
``(theta_i - theta_j) / x_ij`` and bus angles solve ``B theta = p``, where ``B`` is the
susceptance Laplacian. Flows are therefore a *linear* function of bus injections ``p``;
we precompute that linear map (a PTDF matrix) once per topology.

PowerGraph normalises injections per graph, so absolute MW values are unknown. Because the
map is linear, flows computed from normalised injections differ from true DC flows only by a
per-graph scale factor, so every feature we derive is made *scale-free* (ratios to the
pre-outage flows of the same graph).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def island_labels(n_bus: int, f_bus: np.ndarray, t_bus: np.ndarray) -> np.ndarray:
    """Connected-component label of every bus for the given set of in-service branches."""
    adj = coo_matrix((np.ones(len(f_bus)), (f_bus, t_bus)), shape=(n_bus, n_bus))
    return connected_components(adj, directed=False)[1]


def ptdf(n_bus: int, f_bus: np.ndarray, t_bus: np.ndarray, x: np.ndarray, ref_bus: int):
    """Linear map from bus injections to branch flows under the DC approximation.

    Each island is solved separately with its own slack bus: the original reference bus if it
    lies in that island, otherwise the island's first bus. Injections are balanced inside each
    island (island mean removed) and that projection is folded into the returned matrix, so
    ``flows = M @ p`` for any injection vector ``p``.

    Args:
        n_bus: number of buses.
        f_bus, t_bus: [n_branch] 0-based endpoints of the in-service branches.
        x: [n_branch] branch reactances.
        ref_bus: 0-based reference bus of the intact grid.
    Returns:
        M: [n_branch, n_bus] injection-to-flow matrix.
        labels: [n_bus] island label of every bus.
    """
    labels = island_labels(n_bus, f_bus, t_bus)
    M = np.zeros((len(f_bus), n_bus))
    for c in np.unique(labels):
        buses = np.where(labels == c)[0]
        lines = np.where(labels[f_bus] == c)[0]
        if len(buses) < 2 or len(lines) == 0:
            continue  # an isolated bus carries no flow
        local = -np.ones(n_bus, dtype=int)
        local[buses] = np.arange(len(buses))
        A = np.zeros((len(lines), len(buses)))                 # branch-bus incidence
        A[np.arange(len(lines)), local[f_bus[lines]]] = 1.0
        A[np.arange(len(lines)), local[t_bus[lines]]] = -1.0
        Bf = A / x[lines][:, None]                             # diag(1/x) A : angles -> flows
        B = A.T @ Bf                                           # susceptance Laplacian
        slack = local[ref_bus] if labels[ref_bus] == c else 0
        keep = np.delete(np.arange(len(buses)), slack)
        Binv = np.zeros_like(B)
        Binv[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
        balance = np.eye(len(buses)) - 1.0 / len(buses)        # remove island mean injection
        M[np.ix_(lines, buses)] = Bf @ Binv @ balance
    return M, labels


def outage_features(p: np.ndarray, M_pre: np.ndarray, M_post: np.ndarray, alive: np.ndarray,
                    labels_post: np.ndarray, rating: np.ndarray):
    """Scale-free physics features for one graph (one loading condition + one outage set).

    Args:
        p: [n_bus] (normalised) net active injection of every bus.
        M_pre: [n_branch, n_bus] PTDF of the intact grid.
        M_post: [n_alive, n_bus] PTDF of the grid after removing the outaged branches.
        alive: [n_branch] boolean mask of branches still in service.
        labels_post: [n_bus] island labels after the outage.
        rating: [n_branch] branch ratings (all ones if unknown).
    Returns:
        edge: [n_alive, 4] = post-outage flow, change in |flow|, log flow ratio, relative loading.
        node: [n_bus, 2]   = islanded flag, size of the bus's island as a fraction of the grid.
        glob: [5]          = fraction of branches out, fraction of buses islanded,
                             max relative loading, fraction of branches with relative loading > 1,
                             pre-outage flow carried by the outaged branches.
    """
    f_pre = M_pre @ p
    f_post = M_post @ p
    scale = np.abs(f_pre).max() + 1e-12                       # largest pre-outage flow of this graph
    a_pre, a_post = np.abs(f_pre[alive]), np.abs(f_post)
    eps = 0.05 * scale                                        # avoids blow-ups on near-zero flows
    load_pre = np.abs(f_pre) / rating
    load_post = a_post / rating[alive] / (load_pre.max() + 1e-12)
    edge = np.stack([
        f_post / scale,                                       # where the power flows after the outage
        (a_post - a_pre) / scale,                             # how much each line picks up (or sheds)
        np.clip(np.log((a_post + eps) / (a_pre + eps)), -3, 3),
        load_post,                                            # loading relative to the worst pre-outage line
    ], axis=1)

    sizes = np.bincount(labels_post)
    main = sizes.argmax()
    islanded = (labels_post != main).astype(float)
    node = np.stack([islanded, sizes[labels_post] / len(p)], axis=1)

    glob = np.array([
        1.0 - alive.mean(),
        islanded.mean(),
        load_post.max() if len(load_post) else 0.0,
        (load_post > 1.0).mean() if len(load_post) else 0.0,
        np.abs(f_pre[~alive]).sum() / scale,
    ])
    return edge, node, glob
