"""Plot style and helpers for the report figures (used by ``report_figures.ipynb``).

Colours follow a colour-blind-safe categorical palette validated for all pairs of its first
three slots: blue = physics features / our model, orange = the benchmark's original features,
aqua = a third reference. "Tripped" lines use a reserved status red and are always labelled.
"""
from __future__ import annotations

import itertools
import os
from collections import Counter
from itertools import pairwise

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TRIPPED = "#d03b3b"                      # status "critical": only for lines that tripped
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
# Single-hue sequential ramp (light -> dark blue) for magnitudes such as line loading.
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def use_style():
    """Quiet chart style: hairline solid grid, recessive axes, ink-coloured text, 2px lines."""
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "lines.linewidth": 2, "lines.solid_capstyle": "round",
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight",
    })


def save(fig, name: str, fig_dir: str = "figures"):
    """Save a figure as PNG (for viewing) and PDF (vector, for the report)."""
    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"))


def alive_branch_ids(data, f_bus: np.ndarray, t_bus: np.ndarray) -> np.ndarray:
    """Branch index (in the full branch list) of every in-service line of one graph.

    ``data.py`` stores the in-service lines in branch-list order (outaged ones skipped), first
    in the A->B direction, so walking both lists in step recovers which branches were removed.
    """
    n = data.num_edges // 2
    src, dst = data.edge_index[0, :n].numpy(), data.edge_index[1, :n].numpy()
    ids, j = [], 0
    for b, (f, t) in enumerate(zip(f_bus, t_bus)):
        if j < n and src[j] == f and dst[j] == t:
            ids.append(b)
            j += 1
    assert j == n, "edge order does not match the branch list"
    return np.array(ids)


def grid_layout(f_bus: np.ndarray, t_bus: np.ndarray, n_bus: int, seed: int = 0) -> dict:
    """Deterministic 2-D layout of the full grid (no geographic coordinates are available)."""
    g = nx.Graph()
    g.add_nodes_from(range(n_bus))
    g.add_edges_from(zip(f_bus, t_bus))
    return nx.kamada_kawai_layout(g, pos=nx.spring_layout(g, seed=seed))


def draw_grid(ax, pos: dict, f_bus, t_bus, alive_ids, edge_value=None, tripped=None,
              vmin=None, vmax=None, cmap=SEQ_BLUE, label_buses=True):
    """Draw one grid scenario.

    In-service lines are coloured by ``edge_value`` (one value per in-service line, e.g. relative
    loading or learned gate), lines removed by the initial outage are dashed, and lines that
    tripped during the cascade (``tripped``: bool per in-service line) are overlaid in red.
    Returns the colour mappable (for a colourbar) or None.
    """
    alive = np.zeros(len(f_bus), dtype=bool)
    alive[alive_ids] = True
    xy = lambda b: pos[int(b)]
    for b in np.where(~alive)[0]:                                   # initial outage
        (x0, y0), (x1, y1) = xy(f_bus[b]), xy(t_bus[b])
        ax.plot([x0, x1], [y0, y1], color=MUTED, lw=1.5, ls=(0, (3, 2)), zorder=1)
    norm = mpl.colors.Normalize(vmin=vmin if vmin is not None else np.min(edge_value),
                                vmax=vmax if vmax is not None else np.max(edge_value)) if edge_value is not None else None
    seen = Counter()
    for k, b in enumerate(alive_ids):
        (x0, y0), (x1, y1) = xy(f_bus[b]), xy(t_bus[b])
        pair = (min(f_bus[b], t_bus[b]), max(f_bus[b], t_bus[b]))
        off = 0.012 * seen[pair]                                     # separate parallel lines slightly
        seen[pair] += 1
        color = cmap(norm(edge_value[k])) if edge_value is not None else AXIS
        if tripped is not None and tripped[k]:
            ax.plot([x0 + off, x1 + off], [y0 + off, y1 + off], color=TRIPPED, lw=4.5, zorder=2)
        ax.plot([x0 + off, x1 + off], [y0 + off, y1 + off], color=color, lw=2.2, zorder=3)
    nodes = np.array([pos[i] for i in range(len(pos))])
    ax.scatter(nodes[:, 0], nodes[:, 1], s=60, color="white", edgecolor=INK2, linewidth=1, zorder=4)
    if label_buses:
        for i, (x, y) in enumerate(nodes):
            ax.text(x, y, str(i + 1), fontsize=6, ha="center", va="center", color=INK, zorder=5)
    ax.set_axis_off()
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap) if norm is not None else None


def grid_legend_handles():
    """Legend entries for ``draw_grid``."""
    return [Line2D([], [], color=MUTED, lw=1.5, ls=(0, (3, 2)), label="initial outage"),
            Line2D([], [], color=TRIPPED, lw=4.5, label="tripped in cascade")]


def draw_architecture():
    """Block diagram of the final model (v2+context) for the report. Returns the figure."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.75)
    ax.set_axis_off()
    styles = {  # fill, edge
        "data": ("#f1efe8", "#b4b2a9"),
        "model": ("#e6f1fb", BLUE),
        "output": ("#e1f5ee", AQUA),
    }

    def box(x0, y0, x1, y1, kind, title, lines):
        fill, edge = styles[kind]
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=fill, edgecolor=edge, linewidth=1.2))
        cx = (x0 + x1) / 2
        ax.text(cx, y1 - 0.25, title, ha="center", va="top", fontsize=10, fontweight="bold", color=INK)
        for k, line in enumerate(lines):
            ax.text(cx, y1 - 0.68 - 0.34 * k, line, ha="center", va="top", fontsize=8.6, color=INK2)

    def arrow(x0, y0, x1, y1, label=None, label_xy=None, path=None):
        if path is None:
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                         color=INK2, linewidth=1.1))
        else:  # polyline: draw the segments, arrowhead on the last one
            pts = [(x0, y0)] + path + [(x1, y1)]
            for (a, b), (c, d) in pairwise(pts[:-1]):
                ax.plot([a, c], [b, d], color=INK2, lw=1.1)
            ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=12, color=INK2, linewidth=1.1))
        if label:
            ax.text(*label_xy, label, fontsize=8.3, color=INK2, ha="center", va="center")

    box(0.15, 0.75, 2.45, 3.9, "data", "Input graph",
        ["post-outage topology", "buses: 3 benchmark", "+ 2 physics features", "lines: 4 benchmark",
         "+ 4 physics features", "context $u$: 5 values"])
    box(2.85, 1.65, 3.95, 3.0, "model", "Encoder", ["Linear", "5 → 32"])
    box(4.35, 1.45, 6.45, 3.2, "model", "3 × GINE layer",
        [r"$m_{ji}=\mathrm{ReLU}(h_j+W_e e_{ji})$", "", r"$h_i'=\mathrm{MLP}((1{+}\epsilon)h_i+\sum_j m_{ji})$"])
    box(6.95, 0.15, 9.0, 1.65, "model", "Line-trip head",
        [r"$[h_i{+}h_j,\ |h_i{-}h_j|,\ W e_{ij}]$", r"$\rightarrow$ MLP $\rightarrow \sigma$"])
    box(6.95, 2.55, 9.0, 4.2, "model", "Readout",
        [r"$\max_i h_i\ \oplus\ \mathrm{MLP}(u)$", r"$\oplus$ mean / max $P(\mathrm{trip})$", r"$\rightarrow$ MLP"])
    box(9.35, 0.15, 10.9, 1.65, "output", "Line trips", ["probability per line", "loss: weighted BCE"])
    box(9.35, 2.55, 10.9, 4.2, "output", "Demand lost", [r"$\hat{y}$ per graph", "loss: MSE"])

    arrow(2.45, 2.33, 2.85, 2.33)
    arrow(3.95, 2.33, 4.35, 2.33)
    arrow(6.45, 2.9, 6.95, 3.35)                                     # bus summaries -> readout
    arrow(6.45, 1.75, 6.95, 0.95)                                    # bus summaries -> line-trip head
    arrow(9.0, 0.9, 9.35, 0.9)
    arrow(9.0, 3.35, 9.35, 3.35)
    arrow(7.97, 1.65, 7.97, 2.55, "trip summary", (8.55, 2.1))       # multi-task link
    arrow(1.3, 3.9, 7.97, 4.2, "grid context $u$", (4.6, 4.6), path=[(1.3, 4.45), (7.97, 4.45)])
    return fig
