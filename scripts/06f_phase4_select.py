#!/usr/bin/env python
"""Phase 4 - feature selection (training data only), for green / blue / total WF.

Reads : data/processed/features_full_plus_eng.csv   (06c_engineer_features.py)
        data/processed/train_index_<target>.npy     (06_select_features.py; if missing
                                                     the same 80:20 split is recomputed)
Writes: results/metrics/phase4_ranking_<target>.csv        every feature, all methods, reason
        results/metrics/phase4_selected_features.csv       final list per target
        results/metrics/phase4_collinear_pairs_<target>.csv
        results/metrics/phase4_vif_<target>.csv
        results/metrics/phase4_selection_cv.csv            does the chosen set hold up? (train-only CV)
        results/figures/phase4_methods_<target>.png
        metadata/phase4_selected_features.json

Usage:  python scripts/06f_phase4_select.py [--target all] [--corr-threshold 0.9] [--n-features 20]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_score, train_test_split
from xgboost import XGBRegressor

from src.config import get_logger, load_config
from src.engineered_features import ENGINEERED_COLUMNS
from src.io_utils import load_table, save_table
from src.phase4_selection import (add_ranks, collinear_pairs, decide, drop_constant,
                                  feature_source, mutual_info_table, pearson_table,
                                  prune_collinear, vif_table, xgb_table)
from src.preprocess import clean

log = get_logger("06f_phase4")
BLOCK_DEG = 10


def train_rows(cfg, proc: Path, target: str, n: int) -> np.ndarray:
    f = proc / f"train_index_{target}.npy"
    if f.exists():
        idx = np.load(f)
        if len(idx) and idx.max() < n:
            return idx
        log.warning("%s does not fit the cleaned table; recomputing the split", f.name)
    idx_tr, _ = train_test_split(np.arange(n), test_size=cfg["preprocess"]["test_size"],
                                 random_state=cfg["project"]["random_state"], shuffle=True)
    return idx_tr


def cv_r2(cfg, train: pd.DataFrame, feats: list[str], target: str) -> tuple[float, float]:
    blocks = (np.floor(train["lat"] / BLOCK_DEG).astype(int).astype(str) + "_"
              + np.floor(train["lon"] / BLOCK_DEG).astype(int).astype(str))
    groups = pd.factorize(blocks)[0]
    params = dict(cfg["feature_selection"]["xgb_params"])
    model = XGBRegressor(random_state=cfg["project"]["random_state"], n_jobs=-1, **params)
    s = cross_val_score(model, train[feats], train[target], groups=groups,
                        cv=GroupKFold(n_splits=5), scoring="r2")
    return float(s.mean()), float(s.std())


def methods_plot(rank: pd.DataFrame, target: str, out: Path):
    top = rank[rank["selected_final"]].copy()
    norm = lambda s: s / s.max() if s.max() > 0 else s
    top["Pearson |r|"] = norm(top["abs_pearson"])
    top["Mutual info"] = norm(top["mutual_info"])
    top["XGBoost"] = norm(top["xgb_importance"])
    top = top.sort_values("XGBoost")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(top) + 1.5))
    y = np.arange(len(top)); h = 0.26
    ax.barh(y - h, top["Pearson |r|"], h, label="Pearson |r|")
    ax.barh(y, top["Mutual info"], h, label="Mutual information")
    ax.barh(y + h, top["XGBoost"], h, label="XGBoost importance")
    ax.set_yticks(y); ax.set_yticklabels(top["feature"])
    ax.set_xlabel("score (scaled to 1 within each method)")
    ax.set_title(f"Phase 4 - final features, {target} (training rows only)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=7, frameon=False)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="all")
    ap.add_argument("--corr-threshold", type=float, default=0.9)
    ap.add_argument("--n-features", type=int, default=None)
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    proc = Path(cfg["paths"]["processed"]); tables = Path(cfg["paths"]["tables"])
    figs = Path(cfg["paths"]["figures"]); meta = Path(cfg["paths"]["metadata"])
    n_keep = args.n_features or cfg["feature_selection"]["n_features"]
    targets_all = list(cfg["target"]["variables"].values())
    targets = targets_all if args.target == "all" else [args.target]
    seed = cfg["project"]["random_state"]

    full = load_table(proc / "features_full_plus_eng.csv")
    summary, cv_rows, final = [], [], {}
    for target in targets:
        log.info("=== %s ===", target)
        df = clean(cfg, full, target)
        idx = train_rows(cfg, proc, target, len(df))
        train = df.iloc[idx].reset_index(drop=True)          # TRAINING ROWS ONLY from here on
        predictors = [c for c in df.columns if c not in targets_all]
        X, const = drop_constant(train[predictors])
        y = train[target]
        log.info("train rows %d | candidates %d | constant columns dropped: %s",
                 len(train), X.shape[1], const)

        tab = (pearson_table(X, y)
               .merge(mutual_info_table(X, y, seed), on="feature")
               .merge(xgb_table(cfg, X, y), on="feature"))
        rank = add_ranks(tab)
        order = rank.sort_values("xgb_importance", ascending=False)["feature"].tolist()
        paper_top = order[:n_keep]
        kept, skipped = prune_collinear(X, order, n_keep, args.corr_threshold)
        rank = decide(rank, kept, skipped, paper_top, n_keep)
        rank["source"] = [feature_source(f, ENGINEERED_COLUMNS) for f in rank["feature"]]

        save_table(rank, tables / f"phase4_ranking_{target}.csv")
        save_table(collinear_pairs(X, paper_top, args.corr_threshold),
                   tables / f"phase4_collinear_pairs_{target}.csv")
        save_table(vif_table(X, kept), tables / f"phase4_vif_{target}.csv")
        methods_plot(rank, target, figs / f"phase4_methods_{target}.png")

        for i, f in enumerate(kept, 1):
            r = rank[rank.feature == f].iloc[0]
            summary.append({"target": target, "order": i, "feature": f, "source": r["source"],
                            "pearson_r": r["pearson_r"], "rank_pearson": r["rank_pearson"],
                            "rank_mi": r["rank_mi"], "rank_xgb": r["rank_xgb"]})
        final[target] = kept
        overlap = len(set(kept) & set(paper_top))
        log.info("final %d features; overlap with plain top-%d XGBoost list: %d; pruned %d",
                 len(kept), n_keep, overlap, len(skipped))

        if not args.skip_cv:
            sets = {"all_candidates": list(X.columns), "paper_style_top_n": paper_top,
                    "phase4_final": kept}
            for name, feats in sets.items():
                m, s = cv_r2(cfg, train.assign(**{target: y}), feats, target)
                cv_rows.append({"target": target, "feature_set": name, "n_features": len(feats),
                                "cv_r2_mean": m, "cv_r2_std": s, "n_train_rows": len(train)})
                log.info("%s | %-18s n=%3d  CV R2 = %.3f +/- %.3f", target, name, len(feats), m, s)

    save_table(pd.DataFrame(summary), tables / "phase4_selected_features.csv")
    if cv_rows:
        save_table(pd.DataFrame(cv_rows), tables / "phase4_selection_cv.csv")
    meta.mkdir(parents=True, exist_ok=True)
    with open(meta / "phase4_selected_features.json", "w") as fh:
        json.dump(final, fh, indent=2)
    log.info("Phase 4 done. Read results/metrics/phase4_selected_features.csv first.")
