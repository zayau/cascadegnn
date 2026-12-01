"""Aggregate experiment result files into mean ± std tables.

Example::

    python -m cascadegnn.summarise "results/ieee24/*.jsonl" --csv results/ieee24/summary.csv
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pandas as pd

METRICS = ["r2", "r2_batch_mean", "mae", "bal_acc_lost", "severe_recall", "severe_precision", "severe_ap"]
KEYS = ["grid", "split", "model", "features", "ev_weight"]


def load_runs(patterns: list[str]) -> pd.DataFrame:
    """Read every JSON line from files matching the glob patterns (learning curves dropped)."""
    rows = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path) as fh:
                rows += [{k: v for k, v in json.loads(line).items() if k != "curves"} for line in fh if line.strip()]
    df = pd.DataFrame(rows)
    if "ev_weight" not in df:          # runs recorded before the expected-value term existed
        df["ev_weight"] = 0.0
    df["ev_weight"] = df["ev_weight"].fillna(0.0)
    return df


def summarise(df: pd.DataFrame, metrics=METRICS, keys=KEYS, by_fold: bool = False) -> pd.DataFrame:
    """Mean and standard deviation of each metric (NaNs, e.g. folds without severe events, are
    ignored), plus the number of runs aggregated.

    With ``by_fold=True`` the seeds of each fold are averaged first, so the mean and standard
    deviation are over folds. This compares models with different numbers of seeds fairly and
    makes the standard deviation describe fold-to-fold (outage-set) variation.
    """
    runs = df.groupby(keys).size()
    if by_fold:
        df = df.groupby(keys + ["fold"], as_index=False)[metrics].mean()
    g = df.groupby(keys)
    out = g[metrics].agg(lambda s: np.nanmean(s)).add_suffix("_mean")
    out = out.join(g[metrics].agg(lambda s: np.nanstd(s)).add_suffix("_std"))
    out["runs"] = runs
    return out.reset_index()


def to_markdown(summary: pd.DataFrame, metrics=METRICS, keys=KEYS) -> str:
    """Render ``mean ± std`` cells as a GitHub-flavoured markdown table."""
    header = keys + metrics + ["runs"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, r in summary.iterrows():
        cells = [str(r[k]) for k in keys]
        cells += [f"{r[m + '_mean']:.3f} ± {r[m + '_std']:.3f}" for m in metrics]
        lines.append("| " + " | ".join(cells + [str(int(r['runs']))]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="+", help="glob(s) of .jsonl result files")
    ap.add_argument("--csv", help="optional path for the summary as CSV")
    ap.add_argument("--by-fold", action="store_true", help="average seeds within each fold first")
    args = ap.parse_args()
    summary = summarise(load_runs(args.patterns), by_fold=args.by_fold)
    print(to_markdown(summary))
    if args.csv:
        summary.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
