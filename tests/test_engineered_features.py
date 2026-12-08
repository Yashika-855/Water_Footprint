"""Hand-checkable tests for src/engineered_features.py."""
import numpy as np
import pandas as pd
import pytest

from src.engineered_features import (ENGINEERED_COLUMNS, add_engineered_features,
                                     extraterrestrial_radiation)

VARS = ["pr", "sfcWind", "tasmin", "tasmax", "hurs", "rsds"]


def _frame(rows):
    """rows: list of dict(grow=[month numbers], pr={month: mm}, lat=float, rain0=bool)."""
    recs = []
    for r in rows:
        rec = {"lat": r.get("lat", 30.0), "lon": 10.0}
        for m in range(1, 13):
            on = m in r["grow"]
            rec[f"grow_m{m:02d}"] = int(on)
            rec[f"pr_m{m:02d}"] = r["pr"].get(m, 999.0)      # 999 outside season = must be ignored
            rec[f"sfcWind_m{m:02d}"] = 2.0 if on else 99.0
            rec[f"tasmin_m{m:02d}"] = 5.0 if on else -50.0
            rec[f"tasmax_m{m:02d}"] = 15.0 if on else 80.0
            rec[f"hurs_m{m:02d}"] = 60.0 if on else 0.0
            rec[f"rsds_m{m:02d}"] = 200.0 if on else 0.0
        recs.append(rec)
    return pd.DataFrame(recs)


@pytest.fixture
def result():
    df = _frame([
        dict(grow=[3, 4, 5], pr={3: 10.0, 4: 20.0, 5: 30.0}),
        dict(grow=[6], pr={6: 40.0}),
        dict(grow=[1, 2], pr={1: 0.0, 2: 0.0}),
    ])
    out, spec = add_engineered_features({"engineered_features": {"gdd_base_c": 0.0}}, df)
    return out, spec


def test_columns_and_documentation(result):
    out, spec = result
    assert list(out.columns) == ["lat", "lon"] + ENGINEERED_COLUMNS
    assert set(spec["feature"]) == set(ENGINEERED_COLUMNS)


def test_out_of_season_months_are_ignored(result):
    out, _ = result
    assert out.loc[0, "gs_pr_total"] == pytest.approx(60.0)
    assert out.loc[0, "gs_tmax_peak"] == pytest.approx(15.0)
    assert out.loc[0, "gs_wind_mean"] == pytest.approx(2.0)
    assert out.loc[0, "gs_hurs_mean"] == pytest.approx(60.0)


def test_rainfall_cv_and_edge_cases(result):
    out, _ = result
    assert out.loc[0, "gs_pr_cv"] == pytest.approx(np.sqrt(200 / 3) / 20.0)
    assert out.loc[1, "gs_pr_cv"] == 0.0        # one cultivation month
    assert out.loc[2, "gs_pr_cv"] == 0.0        # zero rainfall: no division by zero
    assert out.loc[2, "gs_aridity_index"] == 0.0


def test_gdd_uses_days_in_cultivation_months(result):
    out, _ = result
    # Tmean = 10 degC, base 0 degC, Mar+Apr+May = 31+30+31 days
    assert out.loc[0, "gs_tmean"] == pytest.approx(10.0)
    assert out.loc[0, "gs_gdd"] == pytest.approx(10.0 * 92)


def test_no_missing_or_infinite_values(result):
    out, _ = result
    assert np.isfinite(out[ENGINEERED_COLUMNS].to_numpy()).all()


def test_extraterrestrial_radiation_is_physically_sensible():
    ra = extraterrestrial_radiation(np.array([0.0, 45.0, -45.0]))
    assert ra.shape == (3, 12)
    assert 34 < ra[0].mean() < 40                 # equator is ~36-38 MJ/m2/day all year
    assert 38 < ra[1, 5] < 44                     # 45N around June solstice ~41
    assert ra[1, 5] > ra[1, 11] and ra[2, 11] > ra[2, 5]   # seasons flip with hemisphere


def test_missing_calendar_flags_fail_loudly():
    df = _frame([dict(grow=[3], pr={3: 1.0})]).drop(columns=["grow_m03"])
    with pytest.raises(KeyError):
        add_engineered_features({}, df)