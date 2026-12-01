"""PowerGraph cascading-failure dataset with physics-informed features.

Raw data: ``dataset_cascades.zip`` from the PowerGraph figshare record
(https://figshare.com/articles/dataset/PowerGraph/22820534), unzipped under ``<root>`` so that
``<root>/dataset_cascades/<grid>/<grid>/raw/*.mat`` exists.

Each graph is one (loading condition, outage set) scenario of a grid:

* nodes = buses, features ``p_net, s_net, v`` (PowerGraph, normalised per graph)
  + physics ``islanded, island_frac``;
* edges = in-service branches in both directions, features ``p_flow, q_flow, x, rating``
  (PowerGraph, *pre-outage* values, normalised per graph) + physics
  ``f_post, d_abs, log_ratio, load_post`` from a DC power flow on the post-outage topology;
* targets = demand not served (``y``, regression), its binary / 4-class versions, and the
  ground-truth mask of branches that tripped during the cascade (``edge_mask``).

All feature columns are stored; models pick the columns they use (see ``FEATURE_SETS``), so
one cached file serves every ablation.
"""
from __future__ import annotations

import json
import os.path as osp
import time

import h5py
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset

from .matpower import align_to_blist, load_case, per_graph_normalise
from .physics import outage_features, ptdf

GRIDS = ("ieee24", "ieee39", "ieee118")
NODE_COLS = ["p_net", "s_net", "v", "islanded", "island_frac"]
EDGE_COLS = ["p_flow", "q_flow", "x", "rating", "f_post", "d_abs", "log_ratio", "load_post"]
GLOBAL_COLS = ["frac_out", "frac_islanded", "max_load_post", "frac_overloaded", "shed_flow"]

# Named feature sets: (node columns, edge columns). "base" is exactly what the benchmark provides.
FEATURE_SETS = {
    "base": (NODE_COLS[:3], EDGE_COLS[:4]),
    "phys": (NODE_COLS, EDGE_COLS),
    "base+island": (NODE_COLS, EDGE_COLS[:4]),                 # ablation: islanding only
    "base+flow": (NODE_COLS[:3], EDGE_COLS),                   # ablation: post-outage flows only
}


def feature_columns(name: str) -> tuple[list[int], list[int]]:
    """Indices of the node and edge columns used by a named feature set."""
    nodes, edges = FEATURE_SETS[name]
    return [NODE_COLS.index(c) for c in nodes], [EDGE_COLS.index(c) for c in edges]


def _read_cell(path: str, key: str, step: int = 1) -> list:
    """Read a MATLAB v7.3 cell array (HDF5 object references) as a list of numpy arrays.

    MATLAB stores matrices column-major, so each array is transposed back. Empty cells -> None.
    """
    with h5py.File(path, "r") as f:
        refs = f[key][()].ravel()[::step]
        out = []
        for ref in refs:
            d = f[ref]
            out.append(None if d.attrs.get("MATLAB_empty", 0) else np.array(d).T)
    return out


class PowerGraphCascades(InMemoryDataset):
    """PyG dataset for one PowerGraph cascade grid (``ieee24``, ``ieee39`` or ``ieee118``).

    Args:
        root: folder containing ``dataset_cascades/`` (processed files go to ``root/processed``).
        grid: grid name.
    Attributes:
        meta: dict with dataset statistics and physics sanity checks written during processing.
    """

    def __init__(self, root: str, grid: str, transform=None):
        assert grid in GRIDS, f"grid must be one of {GRIDS}"
        self.grid = grid
        super().__init__(root, transform)
        self.load(self.processed_paths[0])
        with open(self.processed_paths[1]) as fh:
            self.meta = json.load(fh)

    def load(self, path: str, data_cls=Data) -> None:
        """Load the processed file *memory-mapped* instead of copying it into memory.

        PyG's default ``load`` reads the whole file into each process. With ``mmap=True`` the
        tensors stay backed by the file, so parallel training processes share one copy through the
        operating system's page cache. (IEEE-118's processed file is 2.5 GB; six private copies
        exhausted a 16 GB laptop and made the runs thrash.)
        """
        out = torch.load(path, mmap=True, weights_only=True)
        data, self.slices = out[0], out[1]
        if len(out) == 3:
            data_cls = out[2]
        self.data = data_cls.from_dict(data) if isinstance(data, dict) else data

    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, "dataset_cascades", self.grid, self.grid, "raw")

    @property
    def processed_dir(self) -> str:
        return osp.join(self.root, "processed", self.grid)

    @property
    def raw_file_names(self) -> list[str]:
        return ["Bf.mat", "blist.mat", "Ef.mat", "Ef_nc.mat", "exp.mat", "of_bi.mat", "of_mc.mat", "of_reg.mat"]

    @property
    def processed_file_names(self) -> list[str]:
        return ["data.pt", "meta.json"]

    def download(self):
        raise FileNotFoundError(
            f"Raw PowerGraph files not found in {self.raw_dir}. Download dataset_cascades.zip from "
            "https://figshare.com/articles/dataset/PowerGraph/22820534 and unzip it into the dataset root.")

    def process(self):
        t0 = time.time()
        raw = lambda name: osp.join(self.raw_dir, name)
        with h5py.File(raw("blist.mat"), "r") as f:
            blist = np.array(f["bList"]).T.astype(int) - 1          # [n_branch, 2], 0-based
        node_raw = _read_cell(raw("Bf.mat"), "B_f_tot")
        edge_raw = _read_cell(raw("Ef.mat"), "E_f_post")
        expl = _read_cell(raw("exp.mat"), "explainations")
        y_bin = [float(np.ravel(v)[0]) for v in _read_cell(raw("of_bi.mat"), "output_features")]
        y_mc = [int(np.argmax(v)) for v in _read_cell(raw("of_mc.mat"), "category")]
        with h5py.File(raw("of_reg.mat"), "r") as f:
            dns = np.array(f["dns_MW"]).ravel().astype(float)
        n_graph, n_branch = len(node_raw), len(blist)

        # Physical line parameters from MATPOWER, aligned to PowerGraph's branch order, and
        # checked against PowerGraph's own (normalised) reactance and rating columns.
        case = align_to_blist(load_case(self.grid), blist)
        ref_edges = _read_cell(raw("Ef_nc.mat"), "E_f_kenza", step=max(1, n_graph // 500))
        x_ok = bool(np.allclose(ref_edges[0][:, 2], per_graph_normalise(case.x), atol=1e-3))
        if not x_ok:
            raise ValueError(f"{self.grid}: MATPOWER reactances do not match PowerGraph's X column")
        ratings_ok = case.ratings_known and np.allclose(ref_edges[0][:, 3], per_graph_normalise(case.rate_a), atol=1e-3)
        rating = case.rate_a if ratings_ok else np.ones(n_branch)

        n_bus = case.n_bus
        M_pre, _ = ptdf(n_bus, case.f_bus, case.t_bus, case.x, case.ref_bus)
        topo_cache, group_of = {}, {}
        data_list = []
        for i in range(n_graph):
            e = edge_raw[i]
            alive = ~np.all(e == 0, axis=1)                         # outaged branches are all-zero rows
            key = tuple(np.where(~alive)[0])
            if key not in topo_cache:
                topo_cache[key] = ptdf(n_bus, case.f_bus[alive], case.t_bus[alive], case.x[alive], case.ref_bus)
                group_of[key] = len(group_of)
            M_post, labels = topo_cache[key]
            pe, pn, pg = outage_features(node_raw[i][:, 0], M_pre, M_post, alive, labels, rating)

            x = np.concatenate([node_raw[i], pn], axis=1)
            ea = np.concatenate([e[alive], pe], axis=1)
            ea_rev = ea.copy()
            ea_rev[:, EDGE_COLS.index("f_post")] *= -1                  # signed flow flips with direction
            src, dst = blist[alive, 0], blist[alive, 1]
            mask = np.zeros(n_branch)
            if expl[i] is not None:
                mask[np.asarray(expl[i]).astype(int).ravel() - 1] = 1  # 1-based branch ids that tripped
            mask = mask[alive]
            data_list.append(Data(
                x=torch.tensor(x, dtype=torch.float32),
                edge_index=torch.tensor(np.stack([np.r_[src, dst], np.r_[dst, src]]), dtype=torch.long),
                edge_attr=torch.tensor(np.r_[ea, ea_rev], dtype=torch.float32),
                edge_mask=torch.tensor(np.r_[mask, mask], dtype=torch.float32),
                u=torch.tensor(pg, dtype=torch.float32).view(1, -1),
                y=torch.tensor([dns[i]], dtype=torch.float32),
                y_bin=torch.tensor([y_bin[i]], dtype=torch.float32),
                y_mc=torch.tensor([y_mc[i]], dtype=torch.long),
                group=torch.tensor([group_of[key]], dtype=torch.long),
                idx=torch.tensor([i], dtype=torch.long),
            ))

        # Sanity check: DC flows from the injections should reproduce PowerGraph's pre-outage
        # flow pattern (up to the per-graph affine normalisation) on a sample of graphs.
        step = max(1, n_graph // 500)
        r2 = []
        for k, ref in enumerate(ref_edges):
            f_dc = M_pre @ node_raw[k * step][:, 0]
            r2.append(np.corrcoef(f_dc, ref[:, 0])[0, 1] ** 2)
        meta = {
            "grid": self.grid, "n_graphs": n_graph, "n_bus": n_bus, "n_branch": n_branch,
            "n_outage_sets": len(group_of), "ratings_known": bool(ratings_ok),
            "dc_flow_r2_median": float(np.median(r2)), "dc_flow_r2_min": float(np.min(r2)),
            "dns_positive_frac": float((dns > 0).mean()), "process_seconds": round(time.time() - t0, 1),
        }
        self.save(data_list, self.processed_paths[0])
        with open(self.processed_paths[1], "w") as fh:
            json.dump(meta, fh, indent=2)
