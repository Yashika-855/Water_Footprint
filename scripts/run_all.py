#!/usr/bin/env python
"""Run the downstream Phase 3-5 pipeline end to end from master_wheat_dataset.csv.

Use `--from-raw` to also run stages 01-05 (requires raw climate NetCDF files).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

RAW_STAGES = [
    ("01_prepare_wf.py", []),
    ("02_prepare_calendar.py", []),
    ("03_prepare_climate.py", []),
    ("04_prepare_soil.py", []),
    ("05_build_master_dataset.py", []),
]

DOWNSTREAM_STAGES = [
    ("05d_build_features_from_master.py", []),
    ("06c_engineer_features.py", []),
    ("06f_phase4_select.py", ["--target", "all"]),
    ("07_cluster.py", ["--target", "all"]),
    ("08_train_models.py", ["--target", "all"]),
    ("08b_phase5_experiments.py", ["--target", "all"]),
    ("09b_baseline.py", []),
    ("09_evaluate.py", ["--target", "all"]),
    ("09c_final_metrics.py", []),
    ("10_report_figures.py", []),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-raw", action="store_true",
                    help="include raw-data stages 01-05 before Phase 3-5")
    args = ap.parse_args()

    stages = (RAW_STAGES if args.from_raw else []) + DOWNSTREAM_STAGES
    for script, extra in stages:
        print(f"\n{'=' * 72}\n>>> {script} {' '.join(extra)}\n{'=' * 72}")
        rc = subprocess.call([sys.executable, str(HERE / script), *extra])
        if rc != 0:
            print(f"\nFAILED at {script} (exit {rc}). Fix this stage first.")
            sys.exit(rc)
    print("\nPipeline complete. See results/metrics/phase5_all_models_comparison.csv and final_results.csv")
