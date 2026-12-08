#!/usr/bin/env python
"""Phase 3 / step B - do the engineered features add useful information?

Uses TRAINING rows only (the saved 80:20 split), so the test set never
influences any decision. Nothing here changes the saved split files.

Reads : data/processed/clean_<target>.csv        (06_select_features.py)
        data/processed/train_index_<target>.npy  (split_and_scale)
        data/processed/engineered_features.csv   (06c_engineer_features.py)
Writes: results/metrics/eng_screening_<target>.csv   per-feature statistics
        results/metrics/eng_incremental_cv.csv       raw vs raw+engineered, spatial CV
        results/figures/eng_corr_<target>.png        correlation heatmap
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from xgboost import XGBRegressor

from src.config import get_logger, load_config
from src.engineered_features import ENGINEERED_COLUMNS
from src.io_utils import load_table, save_table

log = get_logger("06d_investigate_engineered")
BLOCK_DEG = 10          # spatial CV block size (degrees)


def load_train(cfg: dict, target: str) -> tuple[pd.DataFrame, list[str]]:
    proc = Path(cfg["paths"]["processed"])
    clean = load_table(proc / f"clean_{target}.csv")
    eng = load_table(proc / "engineered_features.csv")
    for d in (clean, eng):                                    # CSV-safe join keys
        d["_klat"], d["_klon"] = d["lat"].round(4), d["lon"].round(4)
    merged = clean.merge(eng[["_klat", "_klon"] + ENGINEERED_COLUMNS],
                         on=["_klat", "_klon"], how="left", validate="one_to_one")
    if len(merged) != len(clean) or merged[ENGINEERED_COLUMNS].isna().any().any():
        raise ValueError("Engineered features could not be matched to every cleaned row.")
    train = merged.iloc[np.load(proc / f"train_index_{target}.npy")].reset_index(drop=True)
    targets = list(cfg["target"]["variables"].values())
    raw = [c for c in clean.columns
           if c not in targets and c not in ("_klat", "_klon")]
    log.info("%s: %d training rows, %d raw features", target, len(train), len(raw))
    return train, raw


def vif(frame: pd.DataFrame) -> pd.Series:
    out = {}
    for col in frame.columns:
        others = frame.drop(columns=col)
        r2 = LinearRegression().fit(others, frame[col]).score(others, frame[col])
        out[col] = np.inf if r2 > 0.999999 else 1.0 / (1.0 - r2)
    return pd.Series(out)


def screen(cfg: dict, train: pd.DataFrame, raw: list[str], target: str) -> pd.DataFrame:
    y = train[target]
    rows = []
    mi = mutual_info_regression(train[ENGINEERED_COLUMNS], y,
                                random_state=cfg["project"]["random_state"])
    vifs = vif(train[ENGINEERED_COLUMNS])
    for col, mi_val in zip(ENGINEERED_COLUMNS, mi):
        vs_raw = train[raw].corrwith(train[col]).abs()
        vs_eng = train[[c for c in ENGINEERED_COLUMNS if c != col]].corrwith(train[col]).abs()
        rows.append({
            "target": target, "feature": col,
            "pearson_r": train[col].corr(y),
            "spearman_rho": spearmanr(train[col], y).statistic,
            "mutual_info": mi_val,
            "max_abs_r_vs_raw": vs_raw.max(), "most_similar_raw": vs_raw.idxmax(),
            "max_abs_r_vs_engineered": vs_eng.max(), "most_similar_engineered": vs_eng.idxmax(),
            "vif_within_engineered": vifs[col],
        })
    res = pd.DataFrame(rows).sort_values("mutual_info", ascending=False)

    plt.figure(figsize=(9, 7))
    sns.heatmap(train[ENGINEERED_COLUMNS + [target]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1, annot_kws={"size": 7})
    plt.title(f"Engineered features vs {target} (training rows only)")
    plt.tight_layout()
    Path(cfg["paths"]["figures"]).mkdir(parents=True, exist_ok=True)
    plt.savefig(Path(cfg["paths"]["figures"]) / f"eng_corr_{target}.png", dpi=150)
    plt.close()
    return res


def incremental_cv(cfg: dict, train: pd.DataFrame, raw: list[str], target: str) -> list[dict]:
    """Spatially blocked 5-fold CV (R2) on training rows: does adding features help?"""
    blocks = (np.floor(train["lat"] / BLOCK_DEG).astype(int).astype(str) + "_"
              + np.floor(train["lon"] / BLOCK_DEG).astype(int).astype(str))
    groups = pd.factorize(blocks)[0]
    cv = GroupKFold(n_splits=5)
    params = dict(cfg["feature_selection"]["xgb_params"])
    sets = {"raw_only": raw,
            "raw_plus_engineered": raw + ENGINEERED_COLUMNS,
            "engineered_plus_latlon": ENGINEERED_COLUMNS + ["lat", "lon"]}
    rows = []
    for name, cols in sets.items():
        model = XGBRegressor(random_state=cfg["project"]["random_state"], n_jobs=-1, **params)
        scores = cross_val_score(model, train[cols], train[target], cv=cv,
                                 groups=groups, scoring="r2")
        rows.append({"target": target, "feature_set": name, "n_features": len(cols),
                     "cv_r2_mean": scores.mean(), "cv_r2_std": scores.std(),
                     "n_train_rows": len(train), "n_spatial_blocks": len(set(groups))})
        log.info("%s | %-24s R2 = %.3f +/- %.3f", target, name, scores.mean(), scores.std())
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="all", help="green_wf | blue_wf | total_wf | all")
    args = ap.parse_args()

    cfg = load_config()
    tables = Path(cfg["paths"]["tables"])
    targets = (list(cfg["target"]["variables"].values())
               if args.target == "all" else [args.target])

    cv_rows = []
    for target in targets:
        train, raw = load_train(cfg, target)
        save_table(screen(cfg, train, raw, target), tables / f"eng_screening_{target}.csv")
        cv_rows += incremental_cv(cfg, train, raw, target)
    save_table(pd.DataFrame(cv_rows), tables / "eng_incremental_cv.csv")