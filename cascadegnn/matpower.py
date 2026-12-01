"""Minimal reader for MATPOWER case files and alignment with PowerGraph branch lists.

PowerGraph only ships per-graph *normalised* line reactances and ratings, so the physical
values needed for a DC power flow are taken from the public MATPOWER case files
(BSD-3 licence, https://github.com/MATPOWER/matpower) stored in ``cascadegnn/grids``.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRID_DIR = Path(__file__).resolve().parent / "grids"

# PowerGraph grid name -> (MATPOWER file, whether its rateA column holds the ratings PowerGraph used)
CASE_FILES = {
    "ieee24": ("case24_ieee_rts.m", True),
    "ieee39": ("case39.m", True),
    "ieee118": ("case118.m", False),  # MATPOWER case118 has no ratings; PowerGraph assigned its own
}


@dataclass
class Case:
    """Static grid data needed for DC power flow, indexed by 0-based bus ids."""

    n_bus: int
    ref_bus: int            # 0-based index of the MATPOWER reference (slack) bus
    f_bus: np.ndarray       # [n_branch] 0-based from-bus of each branch
    t_bus: np.ndarray       # [n_branch] 0-based to-bus of each branch
    x: np.ndarray           # [n_branch] series reactance (p.u.)
    rate_a: np.ndarray      # [n_branch] long-term rating (MVA); zeros if unknown
    ratings_known: bool     # True if rate_a are the ratings used by PowerGraph


def _matrix(text: str, name: str) -> np.ndarray:
    """Parse the numeric block ``mpc.<name> = [ ... ];`` of a MATPOWER file, ignoring comments."""
    block = re.search(rf"mpc\.{name}\s*=\s*\[(.*?)\];", text, re.DOTALL)
    if block is None:
        raise ValueError(f"mpc.{name} not found")
    rows = []
    for line in block.group(1).splitlines():
        line = line.split("%")[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(v) for v in line.split()])
    return np.array(rows)


def load_case(grid: str) -> Case:
    """Load the MATPOWER case matching a PowerGraph grid name (``ieee24``, ``ieee39``, ``ieee118``)."""
    fname, ratings_known = CASE_FILES[grid]
    text = (GRID_DIR / fname).read_text()
    bus, branch = _matrix(text, "bus"), _matrix(text, "branch")
    bus_ids = bus[:, 0].astype(int)
    if not np.array_equal(bus_ids, np.arange(1, len(bus_ids) + 1)):
        raise ValueError("expected contiguous 1-based bus numbering")
    return Case(
        n_bus=len(bus_ids),
        ref_bus=int(np.where(bus[:, 1] == 3)[0][0]),
        f_bus=branch[:, 0].astype(int) - 1,
        t_bus=branch[:, 1].astype(int) - 1,
        x=branch[:, 3],
        rate_a=branch[:, 5],
        ratings_known=ratings_known,
    )


def align_to_blist(case: Case, blist: np.ndarray) -> Case:
    """Reorder/orient the case branches so that branch ``i`` equals PowerGraph's ``blist[i]``.

    PowerGraph's IEEE-118 branch list is sorted differently from MATPOWER and some branches
    are stored with reversed orientation. Branches are matched by unordered bus pair; parallel
    branches between the same buses are matched in order of appearance.

    Args:
        case: MATPOWER case in its own branch order.
        blist: [n_branch, 2] 0-based (from, to) bus pairs in PowerGraph order.
    Returns:
        A new ``Case`` whose branch arrays follow ``blist`` order and orientation.
    """
    pool = defaultdict(list)
    for j, (f, t) in enumerate(zip(case.f_bus, case.t_bus)):
        pool[(min(f, t), max(f, t))].append(j)
    perm = []
    for f, t in blist:
        candidates = pool[(min(f, t), max(f, t))]
        if not candidates:
            raise ValueError(f"branch {f}-{t} not found in MATPOWER case")
        perm.append(candidates.pop(0))
    perm = np.array(perm)
    return Case(case.n_bus, case.ref_bus, blist[:, 0].copy(), blist[:, 1].copy(),
                case.x[perm], case.rate_a[perm], case.ratings_known)


def per_graph_normalise(v: np.ndarray) -> np.ndarray:
    """PowerGraph's normalisation of every feature column: centre by the mean, divide by the range."""
    rng = np.ptp(v)
    return (v - v.mean()) / rng if rng > 0 else np.zeros_like(v)
