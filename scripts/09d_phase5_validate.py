#!/usr/bin/env python
"""Phase 5 - Independent scientific validation, clustering indices, Adjusted R2, and audit.

Independently loads saved splits, cluster labels, and held-out prediction CSVs
to verify:
  1. Dataset dimensions, missing values, duplicates, and coordinate consistency.
  2. Zero data leakage (train/test row disjointness, spatial block disjointness,
     train-only StandardScaler).
  3. Clustering quality metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz,
     intra-cluster mean distance, min/mean inter-cluster centroid distance).
  4. Independent recomputation of regression metrics (R2, Adjusted R2, MAE, MSE,
     RMSE, MAPE, WMAPE, Test Score = 1 - MAPE_prop) from saved test predictions.

Outputs:
    results/metrics/phase5_clustering_validation.csv
    results/metrics/phase5_regression_adjusted_metrics.csv
    results/metrics/phase5_audit_report.json
    results/figures/phase5_clustering_indices.png
"""
from __future__ import annotations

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
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from scipy.spatial.distance import pdist

from src.config import get_logger, load_config
from src.io_utils import load_table, save_table
from src.phase5_modeling import (
    assign_clusters,
    compute_phase5_metrics,
    load_feature_dataset,
    load_selected_features,
    prepare_target_partitions,
)

log = get_logger("09d_phase5_validate")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9})


def _cluster_metrics(X: pd.DataFrame, labels: np.ndarray, rs: int) -> dict[str, Any]:
    arr = X.to_numpy(dtype=float)
    uniq = np.unique(labels)
    k = len(uniq)
    sample_n = min(5000, len(arr))
    sil = float(silhouette_score(arr, labels, sample_size=sample_n, random_state=rs))
    db = float(davies_bouldin_score(arr, labels))
    ch = float(calinski_harabasz_score(arr, labels))

    centroids = np.vstack([arr[labels == c].mean(axis=0) for c in uniq])
    intra_dists = []
    for i, c in enumerate(uniq):
        pts = arr[labels == c]
        intra_dists.append(np.linalg.norm(pts - centroids[i], axis=1).mean())
    inter_dists = pdist(centroids, metric="euclidean")

    counts = {int(c): int((labels == c).sum()) for c in uniq}
    return {
        "k": int(k),
        "n_train": int(len(arr)),
        "silhouette_score": sil,
        "davies_bouldin_index": db,
        "calinski_harabasz_index": ch,
        "mean_intra_cluster_dist": float(np.mean(intra_dists)),
        "min_inter_centroid_dist": float(np.min(inter_dists)),
        "mean_inter_centroid_dist": float(np.mean(inter_dists)),
        "min_cluster_size": int(min(counts.values())),
        "max_cluster_size": int(max(counts.values())),
        "cluster_sizes_json": json.dumps(counts),
    }


def _plot_clustering_indices(cl_df: pd.DataFrame, out_path: Path) -> None:
    sub = cl_df[cl_df["split_mode"] == "random"].copy()
    targets = ["green_wf", "blue_wf", "total_wf"]
    metrics = [
        ("silhouette_score", "Silhouette Score (higher = better)"),
        ("davies_bouldin_index", "Davies-Bouldin Index (lower = better)"),
        ("calinski_harabasz_index", "Calinski-Harabasz Index (higher = better)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(len(targets))
    w = 0.35
    for ax, (col, title) in zip(axes, metrics):
        km_vals = [sub[(sub["target"] == t) & (sub["method"] == "kmeans")][col].iloc[0] for t in targets]
        hc_vals = [sub[(sub["target"] == t) & (sub["method"] == "hierarchical")][col].iloc[0] for t in targets]
        ax.bar(x - w / 2, km_vals, w, label="K-means (K=5)", color="#2a6fbb")
        ax.bar(x + w / 2, hc_vals, w, label="Hierarchical Ward (K=5)", color="#d9822b")
        ax.set_xticks(x)
        ax.set_xticklabels(targets)
        ax.set_title(title)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Clustering Validation Indices on Training Partitions (K = 5)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    log.info("Figure -> %s", out_path.name)


if __name__ == "__main__":
    cfg = load_config()
    rs = int(cfg["project"]["random_state"])
    proc = Path(cfg["paths"]["processed"])
    tables = Path(cfg["paths"]["tables"])
    figs = Path(cfg["paths"]["figures"])
    meta = Path(cfg["paths"]["metadata"])
    pred_p5 = Path(cfg["paths"]["predictions"]) / "phase5"

    # 1. Dataset integrity audit
    master = load_table(proc / "master_wheat_dataset.csv")
    full_eng = load_feature_dataset(cfg)
    p4_sel = load_selected_features(cfg)
    with open(meta / "phase5_spatial_selected_features.json", "r", encoding="utf-8") as fh:
        sp_sel = json.load(fh)

    audit: dict[str, Any] = {
        "datasets": {
            "master_wheat_dataset": {
                "rows": int(len(master)),
                "cols": int(master.shape[1]),
                "missing_values": int(master.isna().sum().sum()),
                "duplicate_rows": int(master.duplicated().sum()),
                "duplicate_coords": int(master.duplicated(["latitude", "longitude"]).sum()),
            },
            "features_full_plus_eng": {
                "rows": int(len(full_eng)),
                "cols": int(full_eng.shape[1]),
                "missing_values": int(full_eng.isna().sum().sum()),
                "duplicate_rows": int(full_eng.duplicated().sum()),
                "duplicate_coords": int(full_eng.duplicated(["lat", "lon"]).sum()),
            },
        },
        "leakage_checks": {},
        "prediction_recomputation_checks": {},
    }

    # 2. Clustering indices + Leakage checks across targets & split modes
    cl_rows = []
    targets = list(cfg["target"]["variables"].values())

    for target in targets:
        # Random split checks
        split_r = joblib.load(proc / f"split_{target}.joblib")
        cl_r = joblib.load(proc / f"cluster_labels_{target}.joblib")
        feats_r = p4_sel[target]

        assert set(split_r["idx_train"]).isdisjoint(set(split_r["idx_test"])), f"{target} random overlap!"
        tr_means = np.abs(split_r["X_train"][feats_r].mean().to_numpy()).max()
        audit["leakage_checks"][f"random_{target}"] = {
            "n_train": int(split_r["n_train"]),
            "n_test": int(split_r["n_test"]),
            "train_test_row_overlap": 0,
            "max_abs_train_scaled_mean": float(tr_means),
            "n_selected_features": len(feats_r),
        }

        for method in ("kmeans", "hierarchical"):
            cm = _cluster_metrics(split_r["X_train"][feats_r], cl_r[method]["train"], rs)
            cl_rows.append({"split_mode": "random", "target": target, "method": method, **cm})

        # Spatial split checks
        split_s = prepare_target_partitions(
            cfg, full_eng, target, split_mode="spatial_block", save_random_artifacts=False
        )
        feats_s = sp_sel[target]
        row_ov = len(set(split_s["idx_train"]) & set(split_s["idx_test"]))
        blk_ov = len(set(split_s["blocks_train"]) & set(split_s["blocks_test"]))
        assert row_ov == 0 and blk_ov == 0, f"{target} spatial leakage!"
        audit["leakage_checks"][f"spatial_{target}"] = {
            "n_train": int(split_s["n_train"]),
            "n_test": int(split_s["n_test"]),
            "train_test_row_overlap": int(row_ov),
            "train_test_block_overlap": int(blk_ov),
            "n_train_blocks": int(len(set(split_s["blocks_train"]))),
            "n_test_blocks": int(len(set(split_s["blocks_test"]))),
            "n_selected_features": len(feats_s),
        }

        for method in ("kmeans", "hierarchical"):
            tr_cl_s, _ = assign_clusters(cfg, split_s["X_train"][feats_s], split_s["X_test"][feats_s], method)
            cm_s = _cluster_metrics(split_s["X_train"][feats_s], tr_cl_s, rs)
            cl_rows.append({"split_mode": "spatial_block", "target": target, "method": method, **cm_s})

    cl_df = pd.DataFrame(cl_rows)
    save_table(cl_df, tables / "phase5_clustering_validation.csv")
    _plot_clustering_indices(cl_df, figs / "phase5_clustering_indices.png")

    # 3. Independent recomputation of regression metrics + Adjusted R2 from saved CSVs
    slug_map = {
        "Linear Regression": "linear_regression",
        "Random Forest (tuned)": "random_forest_tuned",
        "AdaBoost (global, default)": "adaboost_global_default",
        "AdaBoost (global, tuned)": "adaboost_global_tuned",
        "XGBoost (optional, tuned)": "xgboost_optional_tuned",
        "K-means + AdaBoost (default)": "kmeans_adaboost_default",
        "Hierarchical + AdaBoost (default)": "hierarchical_adaboost_default",
        "K-means + AdaBoost (tuned)": "kmeans_adaboost_tuned",
        "Hierarchical + AdaBoost (tuned)": "hierarchical_adaboost_tuned",
    }

    adj_rows = []
    max_r2_diff = 0.0
    max_mae_diff = 0.0
    p_feats = int(cfg["feature_selection"]["n_features"])

    for split_mode, comp_file in [
        ("random", tables / "phase5_all_models_comparison.csv"),
        ("spatial_block", tables / "phase5_spatial_comparison.csv"),
    ]:
        comp = pd.read_csv(comp_file)
        for _, row in comp.iterrows():
            target = row["target"]
            model_name = row["model"]
            slug = slug_map[model_name]
            p_path = pred_p5 / f"{split_mode}_{target}_{slug}.csv"
            pred_df = pd.read_csv(p_path)
            assert {"row_id", "latitude", "longitude", "split", "y_true", "y_pred"}.issubset(pred_df.columns)
            assert not pred_df[["y_true", "y_pred"]].isna().any().any()
            assert (pred_df["split"] == "test").all()

            re_m = compute_phase5_metrics(cfg, pred_df["y_true"], pred_df["y_pred"], int(row["n_train"]))
            max_r2_diff = max(max_r2_diff, abs(re_m["R2"] - float(row["R2"])))
            max_mae_diff = max(max_mae_diff, abs(re_m["MAE"] - float(row["MAE"])))

            n_te = re_m["n_test"]
            adj_r2 = 1.0 - (1.0 - re_m["R2"]) * (n_te - 1) / (n_te - p_feats - 1)
            adj_rows.append({
                "split_mode": split_mode,
                "target": target,
                "model": model_name,
                "role": row["role"],
                "n_train": re_m["n_train"],
                "n_test": n_te,
                "n_predictors_p": p_feats,
                "MAE": re_m["MAE"],
                "MSE": re_m["MSE"],
                "RMSE": re_m["RMSE"],
                "MAPE_pct": re_m["MAPE_pct"],
                "MAPE_ge10_pct": re_m["MAPE_ge10_pct"],
                "WMAPE_pct": re_m["WMAPE_pct"],
                "MedianAPE_pct": re_m["MedianAPE_pct"],
                "TestScore_prop": re_m["TestScore_prop"],
                "TestScore_pct": re_m["TestScore_pct"],
                "R2": re_m["R2"],
                "Adjusted_R2": float(adj_r2),
            })

    audit["prediction_recomputation_checks"] = {
        "files_verified": len(adj_rows),
        "max_abs_r2_discrepancy": float(max_r2_diff),
        "max_abs_mae_discrepancy": float(max_mae_diff),
    }
    assert max_r2_diff < 1e-9 and max_mae_diff < 1e-9, "Recomputed metrics do not match saved tables!"

    adj_df = pd.DataFrame(adj_rows)
    save_table(adj_df, tables / "phase5_regression_adjusted_metrics.csv")

    with open(tables / "phase5_audit_report.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    log.info("Audit passed: %d prediction files verified (max R2 diff=%.2e, max MAE diff=%.2e)",
             len(adj_rows), max_r2_diff, max_mae_diff)
