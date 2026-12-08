#!/usr/bin/env python
"""Phase 3 / step A - build the engineered features and document them.

Reads : data/processed/master_wheat_dataset.csv   (has grow_m01..12)
        data/processed/features_full.csv                   (05d_build_features_from_master.py)
Writes: data/processed/engineered_features.csv             lat, lon + 10 engineered columns
        data/processed/features_full_plus_eng.csv          features_full + engineered columns
        metadata/engineered_feature_dictionary.csv         one documented row per feature
        results/metrics/eng_feature_summary.csv            range / missing check
"""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from src.config import get_logger, load_config
from src.engineered_features import ENGINEERED_COLUMNS, add_engineered_features
from src.io_utils import load_table, save_table

log = get_logger("06c_engineer_features")

if __name__ == "__main__":
    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])

    master = load_table(proc / "master_wheat_dataset.csv")
    eng, spec = add_engineered_features(cfg, master)

    full = load_table(proc / "features_full.csv")
    if len(full) != len(eng) or not np.allclose(full[["lat", "lon"]].to_numpy(),
                                                eng[["lat", "lon"]].to_numpy()):
        raise ValueError("features_full.csv and the master dataset are not row-aligned; "
                         "re-run 05d_build_features_from_master.py on the same master file.")
    plus = full.copy()
    for col in ENGINEERED_COLUMNS:
        plus[col] = eng[col].to_numpy()
    # keep targets as the last columns
    targets = [t for t in cfg["target"]["variables"].values() if t in plus.columns]
    plus = plus[[c for c in plus.columns if c not in targets] + targets]

    summary = eng[ENGINEERED_COLUMNS].describe().T
    summary["n_missing"] = eng[ENGINEERED_COLUMNS].isna().sum()

    save_table(eng, proc / "engineered_features.csv")
    save_table(plus, proc / "features_full_plus_eng.csv")
    save_table(spec, Path(cfg["paths"]["metadata"]) / "engineered_feature_dictionary.csv")
    save_table(summary.reset_index().rename(columns={"index": "feature"}),
               Path(cfg["paths"]["tables"]) / "eng_feature_summary.csv")
    log.info("Done. Check results/metrics/eng_feature_summary.csv for impossible ranges.")
