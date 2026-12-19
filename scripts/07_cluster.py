#!/usr/bin/env python
"""Stage 7 - elbow + silhouette diagnostics, then K-means and hierarchical (K=5).

Integrates Phase 3 (`features_full_plus_eng.csv`) and Phase 4
(`metadata/phase4_selected_features.json`) outputs on training rows only.

Outputs (per target + combined summary):
    data/processed/clean_<target>.csv
    data/processed/split_<target>.joblib
    data/processed/val_folds_<target>.npy
    data/processed/cluster_assignments_<method>_<target>.csv
    data/processed/cluster_labels_<target>.joblib
    results/metrics/cluster_diagnostics_<target>.csv, cluster_diagnostics.csv
    results/metrics/cluster_sizes_<target>.csv, cluster_sizes.csv
    results/figures/elbow_<target>.png, silhouette_<target>.png, cluster_map_<method>_<target>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import joblib
import numpy as np
import pandas as pd

from src.clustering import cluster_size_table, elbow_and_silhouette
from src.config import get_logger, load_config
from src.io_utils import save_table
from src.phase5_modeling import (
    assign_clusters,
    load_feature_dataset,
    load_selected_features,
    prepare_target_partitions,
)
from src.plots import cluster_map, elbow_plot, silhouette_plot

log = get_logger("07_cluster")


def _rename_plot(fig_dir: Path, src_name: str, dst_name: str, keep_src: bool) -> None:
    src = fig_dir / src_name
    dst = fig_dir / dst_name
    if not src.exists():
        return
    if keep_src:
        dst.write_bytes(src.read_bytes())
    else:
        src.replace(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="all",
                    help="green_wf | blue_wf | total_wf | all")
    ap.add_argument("--skip-diagnostics", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    tables = Path(cfg["paths"]["tables"])
    figs = Path(cfg["paths"]["figures"])
    targets = (
        list(cfg["target"]["variables"].values())
        if args.target == "all"
        else [args.target]
    )

    full_df = load_feature_dataset(cfg)
    selected_map = load_selected_features(cfg)

    all_diag: list[pd.DataFrame] = []
    all_sizes: list[pd.DataFrame] = []

    for target in targets:
        log.info("=== Clustering %s ===", target)
        top = selected_map[target]
        split = prepare_target_partitions(
            cfg, full_df, target, split_mode="random", save_random_artifacts=True
        )
        X_tr = split["X_train"][top]
        X_te = split["X_test"][top]

        if not args.skip_diagnostics:
            diag = elbow_and_silhouette(cfg, X_tr)
            diag_t = diag.copy()
            diag_t.insert(0, "target", target)
            all_diag.append(diag_t)
            save_table(diag_t, tables / f"cluster_diagnostics_{target}.csv")
            elbow_plot(diag, figs, cfg["clustering"]["k_final"])
            _rename_plot(figs, "elbow.png", f"elbow_{target}.png", keep_src=(target == "total_wf"))
            silhouette_plot(diag, figs, cfg["clustering"]["k_final"])
            _rename_plot(figs, "silhouette.png", f"silhouette_{target}.png", keep_src=(target == "total_wf"))

        labels = {}
        for method in cfg["clustering"]["methods"]:
            tr_labels, te_labels = assign_clusters(cfg, X_tr, X_te, method=method)
            labels[method] = {"train": tr_labels, "test": te_labels}

            coords_tr = split["coords_train"].rename(columns={"lat": "latitude", "lon": "longitude"})
            assign_tr = coords_tr.copy()
            assign_tr.insert(0, "row_id", split["idx_train"])
            assign_tr["cluster"] = tr_labels
            assign_tr["split"] = "train"

            coords_te = split["coords_test"].rename(columns={"lat": "latitude", "lon": "longitude"})
            assign_te = coords_te.copy()
            assign_te.insert(0, "row_id", split["idx_test"])
            assign_te["cluster"] = te_labels
            assign_te["split"] = "test"

            combined = pd.concat([assign_tr, assign_te], ignore_index=True)
            save_table(combined, proc / f"cluster_assignments_{method}_{target}.csv")
            if target == "total_wf":
                save_table(combined, proc / f"cluster_assignments_{method}.csv")

            cluster_map(split["coords_train"], tr_labels, figs, method)
            _rename_plot(
                figs,
                f"cluster_map_{method}.png",
                f"cluster_map_{method}_{target}.png",
                keep_src=(target == "total_wf"),
            )

        joblib.dump(labels, proc / f"cluster_labels_{target}.joblib")
        sizes_t = cluster_size_table(cfg, {m: v["train"] for m, v in labels.items()})
        sizes_t.insert(0, "target", target)
        all_sizes.append(sizes_t)
        save_table(sizes_t, tables / f"cluster_sizes_{target}.csv")
        log.info("Cluster labels saved for %s", target)

    if all_diag:
        save_table(pd.concat(all_diag, ignore_index=True), tables / "cluster_diagnostics.csv")
    if all_sizes:
        save_table(pd.concat(all_sizes, ignore_index=True), tables / "cluster_sizes.csv")
