#!/usr/bin/env python
"""Stage 8 - cluster-wise AdaBoost regression (base-paper reproduction).

Reads Phase 4 selected features (`metadata/phase4_selected_features.json`),
`split_<target>.joblib`, and `cluster_labels_<target>.joblib`.

Outputs:
    models/adaboost_<method>_<target>.joblib
    results/predictions/<target>_predictions_<method>.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import joblib

from src.config import get_logger, load_config
from src.models import ClusterwiseAdaBoost
from src.phase5_modeling import load_selected_features, make_prediction_frame

log = get_logger("08_train_models")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="all",
                    help="green_wf | blue_wf | total_wf | all")
    args = ap.parse_args()

    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    pred_dir = Path(cfg["paths"]["predictions"])
    pred_dir.mkdir(parents=True, exist_ok=True)
    min_cluster_size = int(cfg.get("phase5", {}).get("min_cluster_size", 20))
    targets = (
        list(cfg["target"]["variables"].values())
        if args.target == "all"
        else [args.target]
    )

    selected_map = load_selected_features(cfg)
    log.info("Hyperparameter source: %s", cfg["model"]["hyperparameter_source"])

    for target in targets:
        split = joblib.load(proc / f"split_{target}.joblib")
        top = selected_map[target]

        label_path = proc / f"cluster_labels_{target}.joblib"
        if not label_path.exists():
            log.warning("%s missing - run 07_cluster.py --target %s first",
                        label_path.name, target)
            continue
        labels = joblib.load(label_path)

        X_tr, X_te = split["X_train"][top], split["X_test"][top]
        y_tr, y_te = split["y_train"], split["y_test"]

        for method in cfg["clustering"]["methods"]:
            model = ClusterwiseAdaBoost(cfg, method, target, min_cluster_size=min_cluster_size)
            model.fit(X_tr, y_tr, labels[method]["train"])
            y_pred = model.predict(X_te, labels[method]["test"])
            model.save(cfg["paths"]["models"])

            pred_df = make_prediction_frame(
                idx_test=split["idx_test"],
                coords_test=split["coords_test"],
                y_true=y_te,
                y_pred=y_pred,
                cluster_labels=labels[method]["test"],
                split_label="test",
            )
            out_path = pred_dir / f"{target}_predictions_{method}.csv"
            pred_df.to_csv(out_path, index=False)
            log.info("[%s/%s] predictions written (%d rows -> %s)",
                     method, target, len(y_pred), out_path.name)
