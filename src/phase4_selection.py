"""Phase 4 - feature selection and final input selection (training data ONLY).

Methods (all fitted on the TRAINING rows; the test rows are never touched here):
  1. Pearson correlation        linear association with the target
  2. Mutual information         any (incl. non-linear) dependence on the target
  3. XGBoost gain importance    model-based ranking (the base paper's 2nd method)
  4. Collinearity pruning       drop a feature that is nearly a copy (|r| >= threshold)
                                of a better-ranked feature that is already kept
  5. VIF on the final set       a check that the kept features are not redundant

Final choice (documented per feature in the ranking table):
  walk the features from best to worst XGBoost importance; keep a feature unless
  it is collinear with one already kept; stop at n_features.
The base-paper style list (plain top-n by XGBoost importance, no pruning) is also
reported so both can be compared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from .config import get_logger

log = get_logger(__name__)


def drop_constant(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Remove columns with a single value in the training rows (no information)."""
    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    return X.drop(columns=const), const


def pearson_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    r = X.apply(lambda col: col.corr(y))
    return pd.DataFrame({"feature": X.columns, "pearson_r": r.to_numpy()}
                        ).assign(abs_pearson=lambda d: d["pearson_r"].abs())


def mutual_info_table(X: pd.DataFrame, y: pd.Series, seed: int) -> pd.DataFrame:
    mi = mutual_info_regression(X.to_numpy(dtype=float), y.to_numpy(dtype=float),
                                n_neighbors=3, random_state=seed)
    return pd.DataFrame({"feature": X.columns, "mutual_info": mi})


def xgb_table(cfg: dict, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    from xgboost import XGBRegressor
    params = dict(cfg["feature_selection"]["xgb_params"])
    model = XGBRegressor(random_state=cfg["project"]["random_state"], n_jobs=-1, **params)
    model.fit(X, y)
    return pd.DataFrame({"feature": X.columns, "xgb_importance": model.feature_importances_})


def add_ranks(tab: pd.DataFrame) -> pd.DataFrame:
    """Rank 1 = strongest, for each method; combined = mean of the three ranks."""
    out = tab.copy()
    out["rank_pearson"] = out["abs_pearson"].rank(ascending=False, method="min")
    out["rank_mi"] = out["mutual_info"].rank(ascending=False, method="min")
    out["rank_xgb"] = out["xgb_importance"].rank(ascending=False, method="min")
    out["rank_mean"] = out[["rank_pearson", "rank_mi", "rank_xgb"]].mean(axis=1)
    return out


def prune_collinear(X: pd.DataFrame, order: list[str], n_keep: int,
                    threshold: float) -> tuple[list[str], dict[str, tuple[str, float]]]:
    """Greedy selection. `order` = features from best to worst.

    A feature is skipped if |Pearson r| >= threshold with a feature already kept.
    Returns (kept, {skipped_feature: (kept_feature_it_copies, r)}).
    """
    corr = X[order].corr().abs()
    kept: list[str] = []
    skipped: dict[str, tuple[str, float]] = {}
    for f in order:
        if len(kept) >= n_keep:
            break
        if kept:
            r = corr.loc[f, kept]
            j = r.idxmax()
            if r[j] >= threshold:
                skipped[f] = (j, float(r[j]))
                continue
        kept.append(f)
    return kept, skipped


def collinear_pairs(X: pd.DataFrame, features: list[str], threshold: float) -> pd.DataFrame:
    c = X[features].corr()
    rows = []
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            if abs(c.loc[a, b]) >= threshold:
                rows.append({"feature_a": a, "feature_b": b, "pearson_r": float(c.loc[a, b])})
    return pd.DataFrame(rows, columns=["feature_a", "feature_b", "pearson_r"])


def vif_table(X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Variance inflation factor = diagonal of the inverse correlation matrix."""
    c = X[features].corr().to_numpy()
    vif = np.diag(np.linalg.pinv(c))
    return pd.DataFrame({"feature": features, "vif": vif}).sort_values("vif", ascending=False)


def feature_source(name: str, engineered: list[str]) -> str:
    if name in engineered:
        return "engineered"
    if name.startswith("soil_"):
        return "soil"
    if name in ("lat", "lon"):
        return "geographic"
    if name.rsplit("_m", 1)[-1].isdigit() and "_m" in name:
        return "climate (monthly)"
    return "crop calendar / other"


def decide(rank: pd.DataFrame, kept: list[str], skipped: dict, paper_top: list[str],
           n_keep: int) -> pd.DataFrame:
    """Add selected flags and a one-line reason for every feature."""
    out = rank.sort_values("xgb_importance", ascending=False).reset_index(drop=True)
    out["selected_paper_style"] = out["feature"].isin(paper_top)
    out["selected_final"] = out["feature"].isin(kept)
    reasons = []
    for f in out["feature"]:
        if f in kept:
            reasons.append(f"kept: XGBoost rank {int(out.loc[out.feature == f, 'rank_xgb'].iloc[0])}, "
                           f"not collinear with a better feature")
        elif f in skipped:
            reasons.append(f"dropped: |r| = {skipped[f][1]:.2f} with kept feature {skipped[f][0]}")
        else:
            reasons.append(f"not selected: below the top {n_keep} after pruning")
    out["reason"] = reasons
    return out
