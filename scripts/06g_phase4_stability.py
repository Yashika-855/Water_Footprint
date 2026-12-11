#!/usr/bin/env python
"""Phase 4 - stability of the selected features.

Correlated features are nearly interchangeable, so the final 20 can change from one
run to the next. This script repeats the Phase 4 selection N times; each repeat uses a
different random 80% of the TRAINING rows and a different random seed for XGBoost.
Selection rule = the Phase 4 rule (XGBoost rank + collinearity pruning). It reports how often each feature is chosen.

Reads : data/processed/features_full_plus_eng.csv, train_index_<target>.npy
Writes: results/metrics/phase4_stability_<target>.csv   feature, times selected, frequency
        results/metrics/phase4_stability_summary.csv    overlap between repeats, core size

Usage:  python scripts/06g_phase4_stability.py [--target all] [--repeats 5] [--corr-threshold 0.9]
Only training rows are used; the test rows are never touched.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.config import get_logger, load_config
from src.engineered_features import ENGINEERED_COLUMNS
from src.io_utils import load_table, save_table
from src.phase4_selection import drop_constant, feature_source, prune_collinear, xgb_table
from src.preprocess import clean

log = get_logger("06g_stability")


def train_rows(cfg, proc, target, n):
    from sklearn.model_selection import train_test_split
    f = proc / f"train_index_{target}.npy"
    if f.exists():
        idx = np.load(f)
        if len(idx) and idx.max() < n:
            return idx
    idx, _ = train_test_split(np.arange(n), test_size=cfg["preprocess"]["test_size"],
                              random_state=cfg["project"]["random_state"], shuffle=True)
    return idx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="all")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--corr-threshold", type=float, default=0.9)
    ap.add_argument("--n-features", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=0.8, help="share of training rows per repeat")
    args = ap.parse_args()

    cfg = load_config()
    proc = Path(cfg["paths"]["processed"]); tables = Path(cfg["paths"]["tables"])
    n_keep = args.n_features or cfg["feature_selection"]["n_features"]
    targets_all = list(cfg["target"]["variables"].values())
    targets = targets_all if args.target == "all" else [args.target]
    base_seed = cfg["project"]["random_state"]
    full = load_table(proc / "features_full_plus_eng.csv")

    summary = []
    for target in targets:
        df = clean(cfg, full, target)
        train = df.iloc[train_rows(cfg, proc, target, len(df))].reset_index(drop=True)
        predictors = [c for c in df.columns if c not in targets_all]
        chosen: list[list[str]] = []
        for r in range(args.repeats):
            seed = base_seed + r
            sub = train.sample(frac=args.fraction, random_state=seed)      # training rows only
            X, _ = drop_constant(sub[predictors]); y = sub[target]
            cfg_r = {**cfg, "project": {**cfg["project"], "random_state": seed}}
            xgb = xgb_table(cfg_r, X, y)
            order = xgb.sort_values("xgb_importance", ascending=False)["feature"].tolist()
            kept, _ = prune_collinear(X, order, n_keep, args.corr_threshold)
            chosen.append(kept)
            log.info("%s repeat %d/%d (seed %d): %d features", target, r + 1, args.repeats, seed, len(kept))

        counts = pd.Series(list(itertools.chain.from_iterable(chosen))).value_counts()
        out = pd.DataFrame({"feature": counts.index, "times_selected": counts.values})
        out["repeats"] = args.repeats
        out["frequency"] = out["times_selected"] / args.repeats
        out["source"] = [feature_source(f, ENGINEERED_COLUMNS) for f in out["feature"]]
        out["stable_core"] = out["times_selected"] == args.repeats
        save_table(out, tables / f"phase4_stability_{target}.csv")

        jac = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in itertools.combinations(chosen, 2)]
        summary.append({"target": target, "repeats": args.repeats,
                        "features_ever_selected": len(out),
                        "stable_core_all_repeats": int(out["stable_core"].sum()),
                        "selected_in_majority": int((out["times_selected"] > args.repeats / 2).sum()),
                        "mean_pairwise_overlap_jaccard": round(float(np.mean(jac)), 3)})
        log.info("%s: core (every repeat) = %d, ever selected = %d, mean Jaccard = %.2f",
                 target, summary[-1]["stable_core_all_repeats"], len(out), np.mean(jac))

    save_table(pd.DataFrame(summary), tables / "phase4_stability_summary.csv")
    log.info("Done. Read results/metrics/phase4_stability_summary.csv first.")
