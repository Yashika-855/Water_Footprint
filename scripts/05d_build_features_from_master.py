#!/usr/bin/env python
"""Stage 5d - build the candidate feature table straight from the master dataset.

Reads : data/processed/master_wheat_dataset.csv   (keyed, corrected master)
Writes: data/processed/features_full.csv          (seven-day rule applied)
        metadata/feature_dictionary.csv

Use this when stages 01-05 cannot be run on this machine (the raw climate files
are not in Git) but the committed master dataset is available. It calls the same
build_feature_table(..., apply_season_mask=True) as stage 05, so the result is
identical. Row order is the same as the master, which 06c relies on.
"""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401

from src.config import get_logger, load_config
from src.features import build_feature_table
from src.io_utils import load_table

log = get_logger("05d_features_from_master")

if __name__ == "__main__":
    cfg = load_config()
    master = load_table(Path(cfg["paths"]["processed"]) / "master_wheat_dataset.csv")
    log.info("Loaded master: %d rows x %d cols", *master.shape)
    table, dictionary = build_feature_table(cfg, master, apply_season_mask=True)
    log.info("features_full.csv: %d rows x %d cols", *table.shape)
