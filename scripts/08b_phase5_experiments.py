#!/usr/bin/env python
"""Phase 5 - Complete modelling, CV tuning, comparative baselines & spatial split.

Implements all Phase 5 requirements from the project specification:
  Protocol A (random 80:20, n_train=15,140, n_test=3,785):
    - Reuses Phase 4 selected features (`metadata/phase4_selected_features.json`),
      Stage 07 cluster labels, and Stage 08 base-paper ClusterwiseAdaBoost models.
    - Adds Baseline Linear Regression, CV-tuned Random Forest, Global AdaBoost
      (default & tuned), CV-tuned Clusterwise AdaBoost (K-means & Hierarchical),
      and clearly labelled optional XGBoost comparison.
  Protocol B (10-degree spatial-block 80:20, n_train=15,106, n_test=3,819):
    - Repeats Phase 4 feature selection STRICTLY on spatial-train rows only.
    - Fits scaler, clustering, 5-fold GroupKFold CV tuning, and all 9 models
      strictly on spatial-train rows, then evaluates once on untouched spatial
      test blocks.

Usage:
    python scripts/08b_phase5_experiments.py [--target all]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import get_logger, load_config
from src.engineered_features import ENGINEERED_COLUMNS
from src.io_utils import save_table
from src.models import ClusterwiseAdaBoost, make_model
from src.phase5_modeling import (
    assign_clusters,
    build_estimator,
    compute_phase5_metrics,
    load_feature_dataset,
    load_selected_features,
    make_prediction_frame,
    prepare_target_partitions,
    select_features_on_train,
    tune_clusterwise_adaboost_cv,
    tune_global_model_cv,
)

log = get_logger("08b_phase5")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9})


def _record_row(
    cfg: dict,
    split_mode: str,
    target: str,
    model_name: str,
    role: str,
    clustering: str,
    is_base_paper: bool,
    is_optional: bool,
    n_train: int,
    y_true: pd.Series,
    y_pred: np.ndarray,
    hyperparam_source: str,
    cv_r2_mean: float | None = None,
) -> dict[str, Any]:
    metrics = compute_phase5_metrics(cfg, y_true, y_pred, n_train=n_train)
    return {
        "split_mode": split_mode,
        "target": target,
        "model": model_name,
        "role": role,
        "clustering": clustering,
        "is_base_paper_reproduction": bool(is_base_paper),
        "is_optional_comparison": bool(is_optional),
        "cv_r2_mean": cv_r2_mean,
        **metrics,
        "hyperparameter_source": hyperparam_source,
    }


def _plot_model_comparison(df_all: pd.DataFrame, out_path: Path) -> None:
    targets = ["green_wf", "blue_wf", "total_wf"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, target in zip(axes, targets):
        sub = df_all[df_all["target"] == target].copy()
        colors = [
            "#888888" if r["is_optional_comparison"]
            else ("#1f77b4" if r["is_base_paper_reproduction"] else "#ff7f0e")
            for _, r in sub.iterrows()
        ]
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub["R2"], color=colors)
        ax.set_yticks(y_pos)
        if ax is axes[0]:
            ax.set_yticklabels(sub["model"])
        ax.invert_yaxis()
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_xlabel("Test R2")
        ax.set_title(target)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        xmin, xmax = float(sub["R2"].min()), float(sub["R2"].max())
        span = max(xmax - xmin, 0.5)
        ax.set_xlim(min(0.0, xmin - 0.12 * span), xmax + 0.18 * span)
        for i, v in enumerate(sub["R2"]):
            offset = 0.02 * span if v >= 0 else -0.02 * span
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, i, f"{v:.3f}", va="center", ha=ha, fontsize=7.5)
    fig.suptitle("Phase 5 Model Comparison on Untouched 80:20 Test Set (blue=base-paper, orange=comparative, grey=optional)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    log.info("Figure -> %s", out_path.name)


def _plot_random_vs_spatial(summary: pd.DataFrame, out_path: Path) -> None:
    targets = ["green_wf", "blue_wf", "total_wf"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), sharey=True)
    for ax, target in zip(axes, targets):
        sub = summary[summary["target"] == target].copy()
        y_pos = np.arange(len(sub))
        h = 0.36
        ax.barh(y_pos - h / 2, sub["random_R2"], h, label="Random 80:20", color="#2a6fbb")
        ax.barh(y_pos + h / 2, sub["spatial_R2"], h, label="Spatial-block 80:20 (10 deg)", color="#d95f02")
        ax.set_yticks(y_pos)
        if ax is axes[0]:
            ax.set_yticklabels(sub["model"])
        ax.invert_yaxis()
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_xlabel("Test R2")
        ax.set_title(target)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.55, -0.02), ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Generalisation Check: Random 80:20 vs Spatially Separated 10-deg Block Split")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)
    log.info("Figure -> %s", out_path.name)


def _plot_spatial_split_map(split_bundle: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    tr = split_bundle["coords_train"]
    te = split_bundle["coords_test"]
    ax.scatter(tr["lon"], tr["lat"], s=2, alpha=0.5, color="#2a6fbb", label=f"Train blocks (n={len(tr):,})")
    ax.scatter(te["lon"], te["lat"], s=2, alpha=0.65, color="#d95f02", label=f"Test blocks (n={len(te):,})")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Spatially Separated 80:20 Partition (10 deg x 10 deg Geographic Blocks)")
    ax.legend(markerscale=4, frameon=True, loc="lower left")
    ax.grid(color="#eeeeee", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    log.info("Figure -> %s", out_path.name)


def _run_protocol_for_target(
    cfg: dict,
    full_df: pd.DataFrame,
    target: str,
    split_mode: str,
    selected_features: list[str],
    split_bundle: dict[str, Any] | None = None,
    cluster_labels: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[pd.DataFrame], dict[str, Any]]:
    rs = int(cfg["project"]["random_state"])
    min_cluster_size = int(cfg.get("phase5", {}).get("min_cluster_size", 20))
    pred_out_dir = Path(cfg["paths"]["predictions"]) / "phase5"
    pred_out_dir.mkdir(parents=True, exist_ok=True)
    proc = Path(cfg["paths"]["processed"])
    pred_dir = Path(cfg["paths"]["predictions"])

    if split_bundle is None:
        split_bundle = prepare_target_partitions(
            cfg, full_df, target, split_mode=split_mode, save_random_artifacts=False
        )

    X_tr_raw = split_bundle["X_train_raw"][selected_features]
    X_tr_s = split_bundle["X_train"][selected_features]
    X_te_s = split_bundle["X_test"][selected_features]
    y_tr = split_bundle["y_train"]
    y_te = split_bundle["y_test"]
    val_folds = split_bundle["val_folds"]
    n_train = split_bundle["n_train"]

    if cluster_labels is None:
        cluster_labels = {}
        for method in cfg["clustering"]["methods"]:
            tr_cl, te_cl = assign_clusters(cfg, X_tr_s, X_te_s, method=method)
            cluster_labels[method] = {"train": tr_cl, "test": te_cl}

    # --- 1. CV Hyperparameter Tuning (training rows only) ---
    rf_params, rf_cv = tune_global_model_cv(
        cfg, "random_forest", X_tr_raw, y_tr, val_folds, target, split_mode
    )
    ada_global_params, ada_global_cv = tune_global_model_cv(
        cfg, "adaboost", X_tr_raw, y_tr, val_folds, target, split_mode
    )
    xgb_params, xgb_cv = tune_global_model_cv(
        cfg, "xgboost", X_tr_raw, y_tr, val_folds, target, split_mode
    )
    ada_km_params, ada_km_cv = tune_clusterwise_adaboost_cv(
        cfg, X_tr_raw, y_tr, val_folds, "kmeans", target, split_mode
    )
    ada_hc_params, ada_hc_cv = tune_clusterwise_adaboost_cv(
        cfg, X_tr_raw, y_tr, val_folds, "hierarchical", target, split_mode
    )

    cv_tables = [rf_cv, ada_global_cv, xgb_cv, ada_km_cv, ada_hc_cv]
    tuned_params = {
        "random_forest": rf_params,
        "adaboost_global": ada_global_params,
        "xgboost_optional": xgb_params,
        "adaboost_kmeans": ada_km_params,
        "adaboost_hierarchical": ada_hc_params,
    }
    cv_best_r2 = {
        "random_forest": float(rf_cv.loc[rf_cv["is_selected"], "cv_r2_mean"].iloc[0]),
        "adaboost_global": float(ada_global_cv.loc[ada_global_cv["is_selected"], "cv_r2_mean"].iloc[0]),
        "xgboost_optional": float(xgb_cv.loc[xgb_cv["is_selected"], "cv_r2_mean"].iloc[0]),
        "adaboost_kmeans": float(ada_km_cv.loc[ada_km_cv["is_selected"], "cv_r2_mean"].iloc[0]),
        "adaboost_hierarchical": float(ada_hc_cv.loc[ada_hc_cv["is_selected"], "cv_r2_mean"].iloc[0]),
    }

    rows: list[dict[str, Any]] = []
    blocks_test = split_bundle["blocks_test"] if split_mode == "spatial_block" else None

    def _save_pred(slug: str, y_pred: np.ndarray, cl: np.ndarray | None = None) -> None:
        df_p = make_prediction_frame(
            idx_test=split_bundle["idx_test"],
            coords_test=split_bundle["coords_test"],
            y_true=y_te,
            y_pred=y_pred,
            cluster_labels=cl,
            blocks_test=blocks_test,
            split_label="test",
        )
        df_p.to_csv(pred_out_dir / f"{split_mode}_{target}_{slug}.csv", index=False)

    # --- 2. Global Models ---
    lr = build_estimator("linear_regression", {}, rs).fit(X_tr_s, y_tr)
    pred_lr = lr.predict(X_te_s)
    _save_pred("linear_regression", pred_lr)
    rows.append(_record_row(
        cfg, split_mode, target, "Linear Regression", "Baseline regression", "none",
        False, False, n_train, y_te, pred_lr, "ordinary least squares (no tuning)",
    ))

    rf = build_estimator("random_forest", rf_params, rs).fit(X_tr_s, y_tr)
    pred_rf = rf.predict(X_te_s)
    _save_pred("random_forest_tuned", pred_rf)
    rows.append(_record_row(
        cfg, split_mode, target, "Random Forest (tuned)", "Tree-based comparison", "none",
        False, False, n_train, y_te, pred_rf, f"5-fold CV tuned: {json.dumps(rf_params)}",
        cv_r2_mean=cv_best_r2["random_forest"],
    ))

    ada_g_def = make_model(cfg).fit(X_tr_s, y_tr)
    pred_ada_g_def = ada_g_def.predict(X_te_s)
    _save_pred("adaboost_global_default", pred_ada_g_def)
    rows.append(_record_row(
        cfg, split_mode, target, "AdaBoost (global, default)", "Global AdaBoost baseline (RQ2)", "none",
        False, False, n_train, y_te, pred_ada_g_def, cfg["model"]["hyperparameter_source"],
    ))

    ada_g_tun = build_estimator("adaboost", ada_global_params, rs).fit(X_tr_s, y_tr)
    pred_ada_g_tun = ada_g_tun.predict(X_te_s)
    _save_pred("adaboost_global_tuned", pred_ada_g_tun)
    rows.append(_record_row(
        cfg, split_mode, target, "AdaBoost (global, tuned)", "Global AdaBoost tuned", "none",
        False, False, n_train, y_te, pred_ada_g_tun, f"5-fold CV tuned: {json.dumps(ada_global_params)}",
        cv_r2_mean=cv_best_r2["adaboost_global"],
    ))

    xgb = build_estimator("xgboost", xgb_params, rs).fit(X_tr_s, y_tr)
    pred_xgb = xgb.predict(X_te_s)
    _save_pred("xgboost_optional_tuned", pred_xgb)
    rows.append(_record_row(
        cfg, split_mode, target, "XGBoost (optional, tuned)", "Optional comparison (not base-paper)", "none",
        False, True, n_train, y_te, pred_xgb, f"5-fold CV tuned: {json.dumps(xgb_params)}",
        cv_r2_mean=cv_best_r2["xgboost_optional"],
    ))

    # --- 3. Cluster-wise AdaBoost (K-means & Hierarchical, K=5) ---
    for method, label_pretty in [("kmeans", "K-means"), ("hierarchical", "Hierarchical")]:
        tr_cl = cluster_labels[method]["train"]
        te_cl = cluster_labels[method]["test"]

        # Default (base-paper reproduction): reuse Stage 08 file if random split & already saved
        stage08_pred_path = pred_dir / f"{target}_predictions_{method}.csv"
        if split_mode == "random" and stage08_pred_path.exists():
            s08 = pd.read_csv(stage08_pred_path)
            if len(s08) == len(y_te) and np.allclose(s08["y_true"].to_numpy(), y_te.to_numpy()):
                pred_def = s08["y_pred"].to_numpy()
            else:
                cw_def = ClusterwiseAdaBoost(cfg, method, target, min_cluster_size=min_cluster_size)
                cw_def.fit(X_tr_s, y_tr, tr_cl)
                pred_def = cw_def.predict(X_te_s, te_cl)
        else:
            cw_def = ClusterwiseAdaBoost(cfg, method, target, min_cluster_size=min_cluster_size)
            cw_def.fit(X_tr_s, y_tr, tr_cl)
            pred_def = cw_def.predict(X_te_s, te_cl)
        _save_pred(f"{method}_adaboost_default", pred_def, cl=te_cl)
        rows.append(_record_row(
            cfg, split_mode, target, f"{label_pretty} + AdaBoost (default)",
            "Base-paper reproduction", method, True, False, n_train, y_te, pred_def,
            cfg["model"]["hyperparameter_source"],
        ))

        # Tuned cluster-wise AdaBoost
        t_params = tuned_params[f"adaboost_{method}"]
        cfg_t = {**cfg, "model": {**cfg["model"], "params": dict(t_params)}}
        cw_tun = ClusterwiseAdaBoost(cfg_t, method, target, min_cluster_size=min_cluster_size)
        cw_tun.fit(X_tr_s, y_tr, tr_cl)
        pred_tun = cw_tun.predict(X_te_s, te_cl)
        _save_pred(f"{method}_adaboost_tuned", pred_tun, cl=te_cl)
        rows.append(_record_row(
            cfg, split_mode, target, f"{label_pretty} + AdaBoost (tuned)",
            "Cluster-wise AdaBoost (CV tuned)", method, False, False, n_train, y_te, pred_tun,
            f"5-fold CV tuned: {json.dumps(t_params)}",
            cv_r2_mean=cv_best_r2[f"adaboost_{method}"],
        ))

    return rows, cv_tables, tuned_params


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="all", help="green_wf | blue_wf | total_wf | all")
    args = ap.parse_args()

    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    tables = Path(cfg["paths"]["tables"])
    figs = Path(cfg["paths"]["figures"])
    meta = Path(cfg["paths"]["metadata"])

    targets = (
        list(cfg["target"]["variables"].values())
        if args.target == "all"
        else [args.target]
    )

    full_df = load_feature_dataset(cfg)
    p4_selected = load_selected_features(cfg)
    all_targets = list(cfg["target"]["variables"].values())
    predictors_all = [c for c in full_df.columns if c not in all_targets]

    random_rows: list[dict[str, Any]] = []
    spatial_rows: list[dict[str, Any]] = []
    all_cv: list[pd.DataFrame] = []
    tuned_record: dict[str, Any] = {"random": {}, "spatial_block": {}}
    spatial_selected_map: dict[str, list[str]] = {}
    spatial_selected_rows: list[dict[str, Any]] = []
    spatial_split_summary: list[dict[str, Any]] = []
    spatial_bundle_for_map = None

    for target in targets:
        log.info("=== Protocol A (Random 80:20) | %s ===", target)
        split_path = proc / f"split_{target}.joblib"
        cl_path = proc / f"cluster_labels_{target}.joblib"
        split_rand = (
            joblib.load(split_path)
            if split_path.exists()
            else prepare_target_partitions(cfg, full_df, target, "random", save_random_artifacts=True)
        )
        cl_rand = joblib.load(cl_path) if cl_path.exists() else None
        r_rows, r_cv, r_tuned = _run_protocol_for_target(
            cfg, full_df, target, "random", p4_selected[target],
            split_bundle=split_rand, cluster_labels=cl_rand,
        )
        random_rows.extend(r_rows)
        all_cv.extend(r_cv)
        tuned_record["random"][target] = r_tuned

        log.info("=== Protocol B (Spatial-block 10-deg 80:20) | %s ===", target)
        split_spat = prepare_target_partitions(
            cfg, full_df, target, split_mode="spatial_block", save_random_artifacts=False
        )
        if spatial_bundle_for_map is None:
            spatial_bundle_for_map = split_spat

        n_tr_blk = len(set(split_spat["blocks_train"]))
        n_te_blk = len(set(split_spat["blocks_test"]))
        overlap_blk = len(set(split_spat["blocks_train"]) & set(split_spat["blocks_test"]))
        spatial_split_summary.append({
            "target": target,
            "block_deg": int(cfg["phase5"]["spatial_block_deg"]),
            "n_total_rows": split_spat["n_train"] + split_spat["n_test"],
            "n_train_rows": split_spat["n_train"],
            "n_test_rows": split_spat["n_test"],
            "n_train_blocks": n_tr_blk,
            "n_test_blocks": n_te_blk,
            "overlapping_blocks": overlap_blk,
        })

        # Repeat Phase 4 feature selection strictly on spatial-train rows only
        kept_sp, rank_sp, vif_sp = select_features_on_train(
            cfg,
            split_spat["X_train_raw"][predictors_all],
            split_spat["y_train"],
            ENGINEERED_COLUMNS,
            n_keep=int(cfg["feature_selection"]["n_features"]),
            corr_threshold=0.9,
        )
        spatial_selected_map[target] = kept_sp
        save_table(rank_sp, tables / f"phase5_spatial_ranking_{target}.csv")
        save_table(vif_sp, tables / f"phase5_spatial_vif_{target}.csv")
        for i, feat in enumerate(kept_sp, 1):
            r = rank_sp[rank_sp["feature"] == feat].iloc[0]
            spatial_selected_rows.append({
                "target": target, "order": i, "feature": feat, "source": r["source"],
                "pearson_r": r["pearson_r"], "rank_pearson": r["rank_pearson"],
                "rank_mi": r["rank_mi"], "rank_xgb": r["rank_xgb"],
                "in_random_phase4": feat in p4_selected[target],
            })

        s_rows, s_cv, s_tuned = _run_protocol_for_target(
            cfg, full_df, target, "spatial_block", kept_sp,
            split_bundle=split_spat, cluster_labels=None,
        )
        spatial_rows.extend(s_rows)
        all_cv.extend(s_cv)
        tuned_record["spatial_block"][target] = s_tuned

    df_rand = pd.DataFrame(random_rows)
    df_spat = pd.DataFrame(spatial_rows)
    df_cv = pd.concat(all_cv, ignore_index=True)

    save_table(df_rand, tables / "phase5_all_models_comparison.csv")
    save_table(df_spat, tables / "phase5_spatial_comparison.csv")
    save_table(df_cv, tables / "phase5_cv_tuning_results.csv")
    save_table(pd.DataFrame(spatial_split_summary), tables / "phase5_spatial_split_summary.csv")
    save_table(pd.DataFrame(spatial_selected_rows), tables / "phase5_spatial_selected_features.csv")

    merged_comp = df_rand[
        ["target", "model", "role", "is_base_paper_reproduction", "is_optional_comparison",
         "n_train", "n_test", "MAE", "RMSE", "MAPE_pct", "WMAPE_pct", "TestScore_prop", "TestScore_pct", "R2"]
    ].merge(
        df_spat[["target", "model", "n_train", "n_test", "MAE", "RMSE", "MAPE_pct", "WMAPE_pct", "TestScore_prop", "TestScore_pct", "R2"]],
        on=["target", "model"],
        suffixes=("_random", "_spatial"),
    )
    merged_comp = merged_comp.rename(columns={
        "MAE_random": "random_MAE", "RMSE_random": "random_RMSE",
        "MAPE_pct_random": "random_MAPE_pct", "WMAPE_pct_random": "random_WMAPE_pct",
        "TestScore_prop_random": "random_TestScore_prop", "TestScore_pct_random": "random_TestScore_pct",
        "R2_random": "random_R2",
        "MAE_spatial": "spatial_MAE", "RMSE_spatial": "spatial_RMSE",
        "MAPE_pct_spatial": "spatial_MAPE_pct", "WMAPE_pct_spatial": "spatial_WMAPE_pct",
        "TestScore_prop_spatial": "spatial_TestScore_prop", "TestScore_pct_spatial": "spatial_TestScore_pct",
        "R2_spatial": "spatial_R2",
    })
    merged_comp["R2_drop_spatial_minus_random"] = merged_comp["spatial_R2"] - merged_comp["random_R2"]
    save_table(merged_comp, tables / "phase5_random_vs_spatial_summary.csv")

    with open(meta / "phase5_tuned_params.json", "w", encoding="utf-8") as fh:
        json.dump(tuned_record, fh, indent=2)
    with open(meta / "phase5_spatial_selected_features.json", "w", encoding="utf-8") as fh:
        json.dump(spatial_selected_map, fh, indent=2)

    if len(targets) == 3:
        _plot_model_comparison(df_rand, figs / "phase5_model_comparison_r2.png")
        _plot_random_vs_spatial(merged_comp, figs / "phase5_random_vs_spatial_r2.png")
    if spatial_bundle_for_map is not None:
        _plot_spatial_split_map(spatial_bundle_for_map, figs / "phase5_spatial_split_map.png")

    log.info("Phase 5 experiments complete.")
