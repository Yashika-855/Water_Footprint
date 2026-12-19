"""Phase 5 - leakage-free partitioning, CV tuning, comparative & clustered modelling.

Implements the Phase 5 specification from the project guide:
  1. Consistent partitions (train / CV validation folds / untouched test) for:
       - Base-paper 80:20 random split (reusing Phase 4 training rows)
       - Spatially separated 10-degree block 80:20 split (with Phase 4 feature
         selection repeated strictly on spatial-train rows only)
  2. Scaling, clustering, and hyperparameter tuning inside training data only.
  3. Base-paper reproduction (K-means & Ward hierarchical K=5 + Clusterwise AdaBoost)
     alongside baseline Linear Regression, Random Forest, Global AdaBoost, and
     clearly labelled optional XGBoost comparison.
  4. Full metric suite (MAE, MSE, RMSE, MAPE, WMAPE, MedianAPE, R2, and paper
     Test Score = 1 - MAPE_prop / 100 - MAPE_pct) plus near-zero sensitivity.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .clustering import fit_clusters
from .config import get_logger
from .evaluation import compute_metrics
from .final_metrics import mape_pct
from .io_utils import load_table, save_table
from .models import ClusterwiseAdaBoost
from .phase4_selection import (
    add_ranks,
    decide,
    drop_constant,
    feature_source,
    mutual_info_table,
    pearson_table,
    prune_collinear,
    vif_table,
    xgb_table,
)
from .preprocess import clean

log = get_logger(__name__)


def load_selected_features(cfg: dict) -> dict[str, list[str]]:
    """Load the target-specific selected features (Phase 4 output by default)."""
    meta_dir = Path(cfg["paths"]["metadata"])
    proc_dir = Path(cfg["paths"]["processed"])
    use_p4 = cfg.get("phase5", {}).get("use_phase4_features", True)

    p4_path = meta_dir / "phase4_selected_features.json"
    legacy_path = proc_dir / "selected_features.json"

    if use_p4:
        if not p4_path.exists():
            raise FileNotFoundError(
                f"{p4_path} is missing. Run `python scripts/06f_phase4_select.py` first."
            )
        with open(p4_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    if not legacy_path.exists():
        raise FileNotFoundError(
            f"{legacy_path} is missing. Run `python scripts/06_select_features.py` first."
        )
    with open(legacy_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_feature_dataset(cfg: dict) -> pd.DataFrame:
    """Load features_full_plus_eng.csv (with Phase 3 engineered features)."""
    proc = Path(cfg["paths"]["processed"])
    path = proc / "features_full_plus_eng.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run `python scripts/05d_build_features_from_master.py` "
            "and `python scripts/06c_engineer_features.py` first."
        )
    df = load_table(path)
    if "lat" not in df.columns and "latitude" in df.columns:
        df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
    return df


def spatial_block_ids(df: pd.DataFrame, block_deg: int = 10) -> np.ndarray:
    """Assign each row to a block_deg x block_deg geographic grid cell ID."""
    lat_b = np.floor(df["lat"].to_numpy(dtype=float) / block_deg).astype(int)
    lon_b = np.floor(df["lon"].to_numpy(dtype=float) / block_deg).astype(int)
    return np.array([f"{la}_{lo}" for la, lo in zip(lat_b, lon_b)])


def prepare_target_partitions(
    cfg: dict,
    full_df: pd.DataFrame,
    target_col: str,
    split_mode: str = "random",
    save_random_artifacts: bool = True,
) -> dict[str, Any]:
    """Clean, partition into train / CV validation folds / test, and scale on train only."""
    pcfg = cfg["preprocess"]
    p5cfg = cfg.get("phase5", {})
    rs = int(cfg["project"]["random_state"])
    test_size = float(pcfg["test_size"])
    n_folds = int(p5cfg.get("cv_folds", 5))
    block_deg = int(p5cfg.get("spatial_block_deg", 10))

    clean_df = clean(cfg, full_df, target_col)
    targets = list(cfg["target"]["variables"].values())
    feature_cols = [c for c in clean_df.columns if c not in targets]
    n = len(clean_df)
    blocks = spatial_block_ids(clean_df, block_deg=block_deg)
    proc = Path(cfg["paths"]["processed"])

    if split_mode == "random":
        tr_file = proc / f"train_index_{target_col}.npy"
        te_file = proc / f"test_index_{target_col}.npy"
        if tr_file.exists() and te_file.exists():
            idx_tr = np.load(tr_file)
            idx_te = np.load(te_file)
            valid = (
                len(idx_tr) + len(idx_te) == n
                and len(set(idx_tr) & set(idx_te)) == 0
                and idx_tr.max() < n
                and idx_te.max() < n
            )
            if not valid:
                log.warning("Existing random split indices for %s incompatible; recomputing.", target_col)
                idx_tr, idx_te = train_test_split(
                    np.arange(n), test_size=test_size, random_state=rs, shuffle=True
                )
        else:
            idx_tr, idx_te = train_test_split(
                np.arange(n), test_size=test_size, random_state=rs, shuffle=True
            )

        val_folds = np.empty(len(idx_tr), dtype=int)
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=rs)
        for fold_id, (_, val_pos) in enumerate(kf.split(idx_tr)):
            val_folds[val_pos] = fold_id

    elif split_mode == "spatial_block":
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=float(p5cfg.get("spatial_test_size", test_size)),
            random_state=rs,
        )
        idx_tr, idx_te = next(gss.split(np.arange(n), groups=blocks))
        tr_blocks = set(blocks[idx_tr])
        te_blocks = set(blocks[idx_te])
        overlap = tr_blocks & te_blocks
        if overlap:
            raise RuntimeError(f"Spatial block leakage detected: {len(overlap)} overlapping blocks.")

        val_folds = np.empty(len(idx_tr), dtype=int)
        gkf = GroupKFold(n_splits=n_folds)
        for fold_id, (_, val_pos) in enumerate(gkf.split(idx_tr, groups=blocks[idx_tr])):
            val_folds[val_pos] = fold_id
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    # Integrity checks
    assert len(set(idx_tr) & set(idx_te)) == 0, "Train/test row overlap!"
    assert len(idx_tr) + len(idx_te) == n, "Train/test row count mismatch!"

    X_tr_raw = clean_df.iloc[idx_tr][feature_cols].reset_index(drop=True)
    X_te_raw = clean_df.iloc[idx_te][feature_cols].reset_index(drop=True)
    y_tr = clean_df.iloc[idx_tr][target_col].reset_index(drop=True)
    y_te = clean_df.iloc[idx_te][target_col].reset_index(drop=True)

    # Fit scaler strictly on training rows
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr_s = pd.DataFrame(scaler.transform(X_tr_raw), columns=feature_cols)
    X_te_s = pd.DataFrame(scaler.transform(X_te_raw), columns=feature_cols)

    coords_tr = clean_df.iloc[idx_tr][["lat", "lon"]].reset_index(drop=True)
    coords_te = clean_df.iloc[idx_te][["lat", "lon"]].reset_index(drop=True)

    split_bundle = {
        "target": target_col,
        "split_mode": split_mode,
        "X_train": X_tr_s,
        "X_test": X_te_s,
        "X_train_raw": X_tr_raw,
        "X_test_raw": X_te_raw,
        "y_train": y_tr,
        "y_test": y_te,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "idx_train": idx_tr,
        "idx_test": idx_te,
        "coords_train": coords_tr,
        "coords_test": coords_te,
        "blocks_train": blocks[idx_tr],
        "blocks_test": blocks[idx_te],
        "val_folds": val_folds,
        "n_train": int(len(idx_tr)),
        "n_test": int(len(idx_te)),
    }

    if split_mode == "random" and save_random_artifacts:
        save_table(clean_df, proc / f"clean_{target_col}.csv")
        np.save(proc / f"train_index_{target_col}.npy", idx_tr)
        np.save(proc / f"test_index_{target_col}.npy", idx_te)
        np.save(proc / f"val_folds_{target_col}.npy", val_folds)
        with open(proc / f"split_meta_{target_col}.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "target": target_col,
                    "split_mode": split_mode,
                    "n_total": int(n),
                    "n_train": int(len(idx_tr)),
                    "n_test": int(len(idx_te)),
                    "cv_folds": n_folds,
                    "test_size": test_size,
                    "random_state": rs,
                    "n_features": len(feature_cols),
                },
                fh,
                indent=2,
            )
        joblib.dump(split_bundle, proc / f"split_{target_col}.joblib")
    elif split_mode == "spatial_block":
        np.save(proc / f"spatial_train_index_{target_col}.npy", idx_tr)
        np.save(proc / f"spatial_test_index_{target_col}.npy", idx_te)
        np.save(proc / f"spatial_val_folds_{target_col}.npy", val_folds)

    return split_bundle


def select_features_on_train(
    cfg: dict,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    engineered_cols: list[str],
    n_keep: int = 20,
    corr_threshold: float = 0.9,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Run Phase 4 feature selection strictly on training rows (zero test leakage)."""
    seed = int(cfg["project"]["random_state"])
    X, _const = drop_constant(X_train_raw)
    tab = (
        pearson_table(X, y_train)
        .merge(mutual_info_table(X, y_train, seed), on="feature")
        .merge(xgb_table(cfg, X, y_train), on="feature")
    )
    rank = add_ranks(tab)
    order = rank.sort_values("xgb_importance", ascending=False)["feature"].tolist()
    paper_top = order[:n_keep]
    kept, skipped = prune_collinear(X, order, n_keep, corr_threshold)
    rank = decide(rank, kept, skipped, paper_top, n_keep)
    rank["source"] = [feature_source(f, engineered_cols) for f in rank["feature"]]
    vif = vif_table(X, kept)
    return kept, rank, vif


def assign_clusters(
    cfg: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit clustering on X_train only and assign X_test to nearest training cluster."""
    rs = int(cfg["project"]["random_state"])
    k = int(cfg["clustering"]["k_final"])

    if method == "kmeans":
        km = KMeans(n_clusters=k, random_state=rs, n_init=10).fit(X_train)
        tr_labels = km.labels_
        te_labels = km.predict(X_test)
    elif method == "hierarchical":
        tr_labels = fit_clusters(cfg, X_train, method="hierarchical")
        unique_c = np.unique(tr_labels)
        cents = np.vstack([X_train.to_numpy()[tr_labels == c].mean(axis=0) for c in unique_c])
        dists = ((X_test.to_numpy()[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
        te_labels = unique_c[dists.argmin(axis=1)]
    else:
        raise ValueError(f"Unknown clustering method: {method}")

    return tr_labels, te_labels


def build_estimator(model_type: str, params: dict[str, Any], random_state: int):
    """Instantiate a scikit-learn / XGBoost regressor from explicit parameters."""
    if model_type == "linear_regression":
        return LinearRegression()
    if model_type == "random_forest":
        return RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            random_state=random_state,
            n_jobs=4,
        )
    if model_type == "adaboost":
        base = DecisionTreeRegressor(
            max_depth=int(params["base_max_depth"]),
            random_state=random_state,
        )
        try:
            return AdaBoostRegressor(
                estimator=base,
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                loss=str(params["loss"]),
                random_state=random_state,
            )
        except TypeError:
            return AdaBoostRegressor(
                base_estimator=base,
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                loss=str(params["loss"]),
                random_state=random_state,
            )
    if model_type == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def _eval_global_fold(
    model_type: str,
    params: dict[str, Any],
    rs: int,
    X_tr_fold: pd.DataFrame,
    y_tr_fold: pd.Series,
    X_va_fold: pd.DataFrame,
    y_va_fold: pd.Series,
) -> tuple[float, float, float]:
    est = build_estimator(model_type, params, random_state=rs)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", clone(est))])
    pipe.fit(X_tr_fold, y_tr_fold)
    pred = pipe.predict(X_va_fold)
    m = compute_metrics(y_va_fold, pred)
    return m["R2"], m["MAE"], m["RMSE"]


def tune_global_model_cv(
    cfg: dict,
    model_type: str,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    val_folds: np.ndarray,
    target: str,
    split_mode: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """5-fold CV hyperparameter tuning on training rows only (scaling fit inside each fold)."""
    rs = int(cfg["project"]["random_state"])
    grid = cfg["phase5"]["tuning"][model_type]
    unique_folds = np.sort(np.unique(val_folds))
    rows = []

    best_r2 = -np.inf
    best_params: dict[str, Any] = dict(grid[0])

    for cand_idx, params in enumerate(grid):
        if model_type == "adaboost":
            fold_metrics = joblib.Parallel(n_jobs=3, prefer="threads")(
                joblib.delayed(_eval_global_fold)(
                    model_type, params, rs,
                    X_train_raw.iloc[val_folds != f], y_train.iloc[val_folds != f],
                    X_train_raw.iloc[val_folds == f], y_train.iloc[val_folds == f],
                )
                for f in unique_folds
            )
        else:
            fold_metrics = [
                _eval_global_fold(
                    model_type, params, rs,
                    X_train_raw.iloc[val_folds != f], y_train.iloc[val_folds != f],
                    X_train_raw.iloc[val_folds == f], y_train.iloc[val_folds == f],
                )
                for f in unique_folds
            ]
        fold_r2 = [fm[0] for fm in fold_metrics]
        fold_mae = [fm[1] for fm in fold_metrics]
        fold_rmse = [fm[2] for fm in fold_metrics]

        mean_r2 = float(np.mean(fold_r2))
        rows.append(
            {
                "split_mode": split_mode,
                "target": target,
                "model_family": model_type,
                "clustering": "none",
                "candidate_id": cand_idx,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_r2_mean": mean_r2,
                "cv_r2_std": float(np.std(fold_r2)),
                "cv_mae_mean": float(np.mean(fold_mae)),
                "cv_rmse_mean": float(np.mean(fold_rmse)),
            }
        )
        if mean_r2 > best_r2:
            best_r2 = mean_r2
            best_params = dict(params)

    cv_df = pd.DataFrame(rows)
    cv_df["is_selected"] = cv_df["params_json"] == json.dumps(best_params, sort_keys=True)
    return best_params, cv_df


def _eval_clusterwise_fold(
    cfg_cand: dict,
    method: str,
    target: str,
    min_cluster_size: int,
    X_f_tr: pd.DataFrame,
    y_f_tr: pd.Series,
    cl_tr: np.ndarray,
    X_f_va: pd.DataFrame,
    y_f_va: pd.Series,
    cl_va: np.ndarray,
) -> tuple[float, float, float]:
    cw = ClusterwiseAdaBoost(cfg_cand, method, target, min_cluster_size=min_cluster_size)
    # Fit only per-cluster models directly when every cluster meets min_cluster_size
    need_fallback = any((cl_tr == c).sum() < min_cluster_size for c in np.unique(cl_tr))
    if need_fallback:
        cw.fit(X_f_tr, y_f_tr, cl_tr)
    else:
        from .models import make_model

        for c in np.unique(cl_tr):
            mask = cl_tr == c
            cw.models[int(c)] = make_model(cfg_cand).fit(X_f_tr[mask], y_f_tr[mask])
        cw.fallback = None
    pred = cw.predict(X_f_va, cl_va)
    m = compute_metrics(y_f_va, pred)
    return m["R2"], m["MAE"], m["RMSE"]


def tune_clusterwise_adaboost_cv(
    cfg: dict,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    val_folds: np.ndarray,
    method: str,
    target: str,
    split_mode: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """5-fold CV tuning for cluster-wise AdaBoost (scaler & clustering fit per fold)."""
    grid = cfg["phase5"]["tuning"]["adaboost"]
    min_cluster_size = int(cfg.get("phase5", {}).get("min_cluster_size", 20))
    unique_folds = np.sort(np.unique(val_folds))

    # Precompute fold-level scalers and cluster assignments (depends only on X_train_raw)
    fold_cache = []
    for f in unique_folds:
        tr_mask = val_folds != f
        va_mask = val_folds == f
        scaler = StandardScaler().fit(X_train_raw.iloc[tr_mask])
        X_f_tr = pd.DataFrame(
            scaler.transform(X_train_raw.iloc[tr_mask]),
            columns=X_train_raw.columns,
        )
        X_f_va = pd.DataFrame(
            scaler.transform(X_train_raw.iloc[va_mask]),
            columns=X_train_raw.columns,
        )
        cl_tr, cl_va = assign_clusters(cfg, X_f_tr, X_f_va, method=method)
        y_f_tr = y_train.iloc[tr_mask].reset_index(drop=True)
        y_f_va = y_train.iloc[va_mask].reset_index(drop=True)
        fold_cache.append((X_f_tr, y_f_tr, cl_tr, X_f_va, y_f_va, cl_va))

    rows = []
    best_r2 = -np.inf
    best_params: dict[str, Any] = dict(grid[0])

    for cand_idx, params in enumerate(grid):
        cfg_cand = {
            **cfg,
            "model": {**cfg["model"], "params": dict(params)},
        }
        fold_metrics = joblib.Parallel(n_jobs=3, prefer="threads")(
            joblib.delayed(_eval_clusterwise_fold)(
                cfg_cand, method, target, min_cluster_size,
                X_f_tr, y_f_tr, cl_tr, X_f_va, y_f_va, cl_va,
            )
            for X_f_tr, y_f_tr, cl_tr, X_f_va, y_f_va, cl_va in fold_cache
        )
        fold_r2 = [fm[0] for fm in fold_metrics]
        fold_mae = [fm[1] for fm in fold_metrics]
        fold_rmse = [fm[2] for fm in fold_metrics]

        mean_r2 = float(np.mean(fold_r2))
        rows.append(
            {
                "split_mode": split_mode,
                "target": target,
                "model_family": "adaboost_clusterwise",
                "clustering": method,
                "candidate_id": cand_idx,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_r2_mean": mean_r2,
                "cv_r2_std": float(np.std(fold_r2)),
                "cv_mae_mean": float(np.mean(fold_mae)),
                "cv_rmse_mean": float(np.mean(fold_rmse)),
            }
        )
        if mean_r2 > best_r2:
            best_r2 = mean_r2
            best_params = dict(params)

    cv_df = pd.DataFrame(rows)
    cv_df["is_selected"] = cv_df["params_json"] == json.dumps(best_params, sort_keys=True)
    return best_params, cv_df


def compute_phase5_metrics(
    cfg: dict,
    y_true,
    y_pred,
    n_train: int,
) -> dict[str, Any]:
    """Compute the complete metric suite required by Word Doc Section 9."""
    eval_cfg = cfg["evaluation"]
    min_abs = float(eval_cfg.get("mape_min_abs_true", 1e-6))
    sens_min = float(eval_cfg.get("blue_sensitivity_min_true", 10.0))

    base = compute_metrics(y_true, y_pred, mape_as_percent=True, min_abs_true=min_abs)
    mape_sens, n_excl_sens = mape_pct(y_true, y_pred, min_abs_true=sens_min)

    return {
        "n_train": int(n_train),
        "n_test": int(base["n"]),
        "MAE": float(base["MAE"]),
        "MSE": float(base["MSE"]),
        "RMSE": float(base["RMSE"]),
        "MAPE_pct": float(base["MAPE"]),
        "TestScore_prop": float(base["test_score"]),
        "TestScore_pct": float(base["TestScore_pct"]),
        "R2": float(base["R2"]),
        "WMAPE_pct": float(base["WMAPE"]),
        "MedianAPE_pct": float(base["MedianAPE"]),
        "n_excluded_from_MAPE": int(base["n_excluded_from_MAPE"]),
        "MAPE_ge10_pct": float(mape_sens),
        "n_excluded_lt10": int(n_excl_sens),
    }


def make_prediction_frame(
    idx_test: np.ndarray,
    coords_test: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    cluster_labels: np.ndarray | None = None,
    blocks_test: np.ndarray | None = None,
    split_label: str = "test",
) -> pd.DataFrame:
    """Build standardised prediction CSV with row/location identifiers for reproducibility."""
    out = pd.DataFrame(
        {
            "row_id": idx_test.astype(int),
            "latitude": coords_test["lat"].to_numpy(dtype=float),
            "longitude": coords_test["lon"].to_numpy(dtype=float),
            "split": split_label,
        }
    )
    if blocks_test is not None:
        out["spatial_block"] = blocks_test
    if cluster_labels is not None:
        out["cluster"] = cluster_labels.astype(int)
    out["y_true"] = np.asarray(y_true, dtype=float)
    out["y_pred"] = np.asarray(y_pred, dtype=float)
    return out
