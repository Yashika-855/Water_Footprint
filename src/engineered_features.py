"""Phase 3 - engineered (derived) features for the wheat water-footprint project.

Design rules (from the student instructions):
  * every feature is a ROW-WISE function of that row's own climate / calendar
    inputs - no target value, no cross-row statistic, no fitted object - so a
    feature can never leak information between train and test rows;
  * a feature is only built when the available data support it; anything that
    is skipped is listed in SKIPPED_FEATURES with the reason;
  * every feature is documented in ENGINEERED_SPEC, which is written to
    metadata/engineered_feature_dictionary.csv.

Inputs expected in the dataframe (produced by Modules 2-5):
    pr_m01..12 (mm/month, monthly SUM)      sfcWind_m01..12 (m/s)
    tasmin_m01..12, tasmax_m01..12 (degC)   hurs_m01..12 (%)
    rsds_m01..12 (W/m2)                     grow_m01..12 (1 = cultivation month)
    lat (degrees)
All monthly columns are 2010-2019 multi-year monthly means (config.yaml).
"cultivation month" follows the paper's seven-day rule (crop_calendar.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import get_logger

log = get_logger(__name__)

MONTHS = range(1, 13)
DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
MID_MONTH_DOY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349],
                         dtype=float)
GSC = 0.0820            # solar constant, MJ m-2 min-1 (FAO-56 eq. 21)
MJ_TO_MM = 0.408        # MJ m-2 day-1 -> mm/day of evaporated water (FAO-56)

ENGINEERED_COLUMNS = [
    "gs_pr_total", "gs_pr_cv", "gs_tmean", "gs_tmax_peak", "gs_gdd",
    "gs_hurs_mean", "gs_wind_mean", "gs_rsds_mean", "gs_et0_total",
    "gs_aridity_index",
]

SKIPPED_FEATURES = {
    "n_hot_days (tasmax > threshold)":
        "needs DAILY tasmax; Module 3 stores only the 2010-2019 monthly "
        "climatology, so a day count cannot be computed honestly. gs_tmax_peak "
        "is the monthly-resolution proxy. Optional extension: count days in "
        "src/climate.py before the monthly aggregation.",
    "soil water-holding capacity":
        "config soil.attributes = ['DOMSOI'] only. Available-water capacity "
        "needs texture / depth / organic-matter attributes that are not "
        "verified against the paper's Table 1, so it is NOT calculated.",
    "gs_rsds_total":
        "equals gs_rsds_mean x season length x 0.0864 (MJ/m2): perfectly "
        "redundant with two existing features, so only the mean is kept.",
    "growing duration":
        "already available as season_length_days (Module 2); not re-created.",
}

ENGINEERED_SPEC = [
    dict(feature="gs_pr_total",
         formula="sum over cultivation months m of pr_m", inputs="pr_m01..12, grow_m01..12",
         source="GSWP3-W5E5 + GGCMI calendar", unit="mm per season",
         period="cultivation months (7-day rule), 2010-2019 mean",
         justification="Total rainfall available to the crop; the main supply term of green water.",
         overlap="Correlates with the individual pr_mXX columns it sums and with gs_aridity_index."),
    dict(feature="gs_pr_cv",
         formula="population std / mean of pr_m over cultivation months (0 if mean = 0 or 1 month)",
         inputs="pr_m01..12, grow_m01..12", source="GSWP3-W5E5 + GGCMI calendar",
         unit="dimensionless", period="cultivation months",
         justification="Evenness of rainfall: the same total is more useful to a crop when spread evenly.",
         overlap="Low expected overlap; depends on season length (few months -> noisy). Monthly, not daily, variability."),
    dict(feature="gs_tmean",
         formula="mean over cultivation months of (tasmin_m + tasmax_m) / 2", inputs="tasmin, tasmax, grow",
         source="GSWP3-W5E5", unit="degC", period="cultivation months",
         justification="Thermal conditions during growth; controls development rate and evaporative demand (Porter & Gawith 1999).",
         overlap="High overlap with gs_gdd and gs_et0_total; check VIF."),
    dict(feature="gs_tmax_peak",
         formula="max over cultivation months of tasmax_m", inputs="tasmax, grow",
         source="GSWP3-W5E5", unit="degC", period="cultivation months",
         justification="Monthly-resolution proxy for heat exposure (true hot-day counts need daily data).",
         overlap="Correlated with gs_tmean."),
    dict(feature="gs_gdd",
         formula="sum over cultivation months of max(Tmean_m - Tbase, 0) x days_in_month; Tbase from config (default 0 degC)",
         inputs="tasmin, tasmax, grow", source="GSWP3-W5E5", unit="degC day",
         period="cultivation months",
         justification="Accumulated thermal time (McMaster & Wilhelm 1997); Tbase = 0 degC is the common choice for wheat.",
         overlap="Strongly tied to gs_tmean x season length. Monthly-mean GDD under-estimates daily GDD when Tmean is near Tbase."),
    dict(feature="gs_hurs_mean",
         formula="mean over cultivation months of hurs_m", inputs="hurs, grow",
         source="GSWP3-W5E5", unit="%", period="cultivation months",
         justification="Atmospheric moisture; lower humidity raises evaporative demand.",
         overlap="Negatively related to gs_et0_total / temperature."),
    dict(feature="gs_wind_mean",
         formula="mean over cultivation months of sfcWind_m", inputs="sfcWind, grow",
         source="GSWP3-W5E5", unit="m/s", period="cultivation months",
         justification="Wind removes humid air from the canopy and raises evaporative demand.",
         overlap="Low expected overlap."),
    dict(feature="gs_rsds_mean",
         formula="mean over cultivation months of rsds_m", inputs="rsds, grow",
         source="GSWP3-W5E5", unit="W/m2", period="cultivation months",
         justification="Energy available for photosynthesis and evaporation.",
         overlap="Correlated with latitude and gs_et0_total."),
    dict(feature="gs_et0_total",
         formula="sum over cultivation months of 0.0023 x 0.408 x Ra_m x (Tmean_m + 17.8) x sqrt(max(tasmax_m - tasmin_m, 0)) x days_in_month",
         inputs="tasmin, tasmax, lat, grow", source="GSWP3-W5E5 + latitude (Hargreaves-Samani 1985, FAO-56 Ra)",
         unit="mm per season", period="cultivation months",
         justification="Temperature-based reference evapotranspiration = crop water demand proxy; demand minus rainfall drives irrigation (blue water).",
         overlap="Derived only from temperature + latitude; overlaps gs_tmean and gs_gdd. Confirm the choice with your supervisor."),
    dict(feature="gs_aridity_index",
         formula="gs_pr_total / gs_et0_total (0 if ET0 = 0)", inputs="gs_pr_total, gs_et0_total",
         source="derived", unit="dimensionless", period="cultivation months",
         justification="Supply/demand ratio; low values mean rainfall cannot meet demand, so blue water is needed.",
         overlap="Ratio of two other engineered features: inspect before keeping all three."),
]


def _monthly(df: pd.DataFrame, var: str) -> np.ndarray:
    cols = [f"{var}_m{m:02d}" for m in MONTHS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for '{var}': {missing}")
    return df[cols].to_numpy(dtype=float)


def _grow_mask(df: pd.DataFrame) -> np.ndarray:
    cols = [f"grow_m{m:02d}" for m in MONTHS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing cultivation flags {missing}. Use the aligned master "
                       "dataset (it still carries grow_m01..12), not features_full.csv.")
    g = df[cols].to_numpy() == 1
    if (g.sum(axis=1) == 0).any():
        raise ValueError("Some rows have no cultivation month; Module 2 should have removed them.")
    return g


def _gs_sum(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    return np.where(g, x, 0.0).sum(axis=1)


def _gs_mean(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    return _gs_sum(x, g) / g.sum(axis=1)


def extraterrestrial_radiation(lat_deg: np.ndarray) -> np.ndarray:
    """Ra (MJ m-2 day-1) at mid-month for each latitude -> array (n, 12). FAO-56 eq. 21."""
    phi = np.radians(np.asarray(lat_deg, dtype=float))[:, None]
    j = MID_MONTH_DOY[None, :]
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * j / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * GSC * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    return np.maximum(ra, 0.0)


def add_engineered_features(cfg: dict, df: pd.DataFrame
                            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (lat, lon + engineered columns, feature documentation table)."""
    if "lat" not in df.columns and "latitude" in df.columns:
        df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
    tbase = float(cfg.get("engineered_features", {}).get("gdd_base_c", 0.0))

    g = _grow_mask(df)
    pr, wind = _monthly(df, "pr"), _monthly(df, "sfcWind")
    tmin, tmax = _monthly(df, "tasmin"), _monthly(df, "tasmax")
    hurs, rsds = _monthly(df, "hurs"), _monthly(df, "rsds")
    tmean = (tmin + tmax) / 2.0

    out = pd.DataFrame({"lat": df["lat"].to_numpy(), "lon": df["lon"].to_numpy()})

    out["gs_pr_total"] = _gs_sum(pr, g)
    mean_pr = _gs_mean(pr, g)
    std_pr = np.sqrt(_gs_mean((pr - mean_pr[:, None]) ** 2, g))      # population std
    out["gs_pr_cv"] = np.divide(std_pr, mean_pr, out=np.zeros_like(std_pr), where=mean_pr > 0)
    out["gs_tmean"] = _gs_mean(tmean, g)
    out["gs_tmax_peak"] = np.where(g, tmax, -np.inf).max(axis=1)
    out["gs_gdd"] = _gs_sum(np.maximum(tmean - tbase, 0.0) * DAYS_IN_MONTH, g)
    out["gs_hurs_mean"] = _gs_mean(hurs, g)
    out["gs_wind_mean"] = _gs_mean(wind, g)
    out["gs_rsds_mean"] = _gs_mean(rsds, g)

    ra = extraterrestrial_radiation(out["lat"].to_numpy())
    et0_day = np.maximum(
        0.0023 * MJ_TO_MM * ra * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0.0)), 0.0)
    out["gs_et0_total"] = _gs_sum(et0_day * DAYS_IN_MONTH, g)
    out["gs_aridity_index"] = np.divide(
        out["gs_pr_total"].to_numpy(), out["gs_et0_total"].to_numpy(),
        out=np.zeros(len(out)), where=out["gs_et0_total"].to_numpy() > 0)

    n_bad = int((~np.isfinite(out[ENGINEERED_COLUMNS].to_numpy())).sum())
    if n_bad:
        raise ValueError(f"{n_bad} non-finite engineered values - inspect the inputs.")
    log.info("Built %d engineered features for %d rows (GDD base %.1f degC)",
             len(ENGINEERED_COLUMNS), len(out), tbase)
    for name, why in SKIPPED_FEATURES.items():
        log.info("Not built: %s -> %s", name, why)

    spec = pd.DataFrame(ENGINEERED_SPEC)
    spec["complete_for_all_records"] = "yes (no NaN; checked at build time)"
    spec["target_or_leakage_risk"] = "none - uses only climate/calendar/latitude of the same row"
    return out, spec