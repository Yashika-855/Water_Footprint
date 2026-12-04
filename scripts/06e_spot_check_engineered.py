#!/usr/bin/env python
"""Phase 3 / step C - verify the engineered features independently.

1. Hand-check: for locations from different climates (10th / 50th / 90th latitude
   percentile) every feature is recomputed with plain Python loops - a different
   code path from the vectorised pipeline - and compared with the saved value.
2. Range check: every row must be finite and physically plausible.
3. Soil check: lists rows that have no soil class (all soil_ columns zero).

Reads : data/processed/master_wheat_dataset_aligned.csv, data/processed/engineered_features.csv
Writes: results/metrics/eng_spot_check.csv, results/metrics/rows_missing_soil.csv
Exit code 1 if any hand-check or range check fails.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.config import get_logger, load_config
from src.io_utils import load_table, save_table

log = get_logger("06e_spot_check_engineered")

DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MID_DOY = [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]
QUANTILES = (0.10, 0.50, 0.90)
RANGES = {  # feature: (min, max) - generous physical bounds
    "gs_pr_total": (0, 6000), "gs_pr_cv": (0, 5), "gs_tmean": (-40, 45),
    "gs_tmax_peak": (-40, 55), "gs_gdd": (0, 12000), "gs_hurs_mean": (0, 100),
    "gs_wind_mean": (0, 30), "gs_rsds_mean": (0, 450), "gs_et0_total": (0, 3500),
    "gs_aridity_index": (0, 200),
}


def ra_mm_day(lat_deg: float, doy: float) -> float:
    """Extraterrestrial radiation expressed as mm/day of evaporation (FAO-56)."""
    phi = math.radians(lat_deg)
    dr = 1 + 0.033 * math.cos(2 * math.pi * doy / 365)
    delta = 0.409 * math.sin(2 * math.pi * doy / 365 - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta))))
    ra = (24 * 60 / math.pi) * 0.0820 * dr * (
        ws * math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.sin(ws))
    return max(ra, 0.0) * 0.408


def by_hand(row: pd.Series, tbase: float) -> dict:
    months = [m for m in range(1, 13) if row[f"grow_m{m:02d}"] == 1]
    g = lambda v, m: float(row[f"{v}_m{m:02d}"])
    pr = [g("pr", m) for m in months]
    tmean = {m: (g("tasmin", m) + g("tasmax", m)) / 2 for m in months}
    mean_pr = sum(pr) / len(pr)
    std_pr = math.sqrt(sum((x - mean_pr) ** 2 for x in pr) / len(pr))
    et0 = sum(max(0.0, 0.0023 * ra_mm_day(row["lat"], MID_DOY[m - 1]) * (tmean[m] + 17.8)
                  * math.sqrt(max(g("tasmax", m) - g("tasmin", m), 0.0))) * DAYS[m - 1]
              for m in months)
    return {
        "gs_pr_total": sum(pr),
        "gs_pr_cv": std_pr / mean_pr if mean_pr > 0 else 0.0,
        "gs_tmean": sum(tmean.values()) / len(months),
        "gs_tmax_peak": max(g("tasmax", m) for m in months),
        "gs_gdd": sum(max(tmean[m] - tbase, 0.0) * DAYS[m - 1] for m in months),
        "gs_hurs_mean": sum(g("hurs", m) for m in months) / len(months),
        "gs_wind_mean": sum(g("sfcWind", m) for m in months) / len(months),
        "gs_rsds_mean": sum(g("rsds", m) for m in months) / len(months),
        "gs_et0_total": et0,
        "gs_aridity_index": sum(pr) / et0 if et0 > 0 else 0.0,
    }


if __name__ == "__main__":
    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    tbase = float(cfg.get("engineered_features", {}).get("gdd_base_c", 0.0))
    master = load_table(proc / "master_wheat_dataset_aligned.csv").rename(
        columns={"latitude": "lat", "longitude": "lon"})
    eng = load_table(proc / "engineered_features.csv")
    if len(master) != len(eng):
        sys.exit("master and engineered_features differ in length - re-run 06c_engineer_features.py")

    failures = 0
    rows = []
    order = master["lat"].rank(method="first").sort_values().index.to_numpy()
    for q in QUANTILES:
        idx = int(order[int(q * (len(order) - 1))])
        expected, saved = by_hand(master.loc[idx], tbase), eng.loc[idx]
        for feat, val in expected.items():
            ok = bool(np.isclose(val, saved[feat], rtol=1e-6, atol=1e-6))
            failures += not ok
            rows.append({"row": idx, "lat": master.loc[idx, "lat"], "lon": master.loc[idx, "lon"],
                         "feature": feat, "by_hand": val, "pipeline": saved[feat],
                         "abs_diff": abs(val - saved[feat]), "match": ok})
    check = pd.DataFrame(rows)
    save_table(check, Path(cfg["paths"]["tables"]) / "eng_spot_check.csv")
    pd.set_option("display.width", 200)
    print("\nHAND-CHECK (3 locations x 10 features)")
    print(check.pivot(index="feature", columns="row", values="match").to_string())
    print(f"hand-check mismatches: {failures}")

    print("\nRANGE CHECK (all rows)")
    for feat, (lo, hi) in RANGES.items():
        s = eng[feat]
        bad = int((~np.isfinite(s) | (s < lo) | (s > hi)).sum())
        failures += bad > 0
        print(f"  {feat:18s} min {s.min():10.2f}  max {s.max():10.2f}  "
              f"outside [{lo}, {hi}]: {bad}")

    soil_cols = [c for c in master.columns if c.startswith("soil_")]
    print("\nSOIL CHECK")
    if soil_cols:
        none = master[(master[soil_cols] == 0).all(axis=1)]
        save_table(none[["lat", "lon"]], Path(cfg["paths"]["tables"]) / "rows_missing_soil.csv")
        print(f"  rows with no soil class: {len(none)} of {len(master)} "
              f"(saved to results/metrics/rows_missing_soil.csv)")
    else:
        print("  no soil_ columns found in the master file")

    print("\nRESULT:", "PASS" if failures == 0 else f"FAIL ({failures} problem(s))")
    sys.exit(1 if failures else 0)