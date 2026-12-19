"""Tests for Phase 5 partitioning, zero-leakage tuning, clustering, and metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import load_config
from src.phase5_modeling import (
    assign_clusters,
    compute_phase5_metrics,
    make_prediction_frame,
    prepare_target_partitions,
    spatial_block_ids,
)


def _synthetic_dataset(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Spread across distinct 10-degree spatial blocks so GroupShuffleSplit has plenty of groups
    lats = np.repeat(np.linspace(-35, 55, 12), n // 12) + rng.uniform(-1, 1, n)
    lons = np.tile(np.linspace(-100, 120, 12), n // 12) + rng.uniform(-1, 1, n)
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(10, 3, n)
    f3 = rng.uniform(0, 100, n)
    green = 400 + 50 * f1 + 10 * f2 + rng.normal(0, 5, n)
    blue = np.maximum(5.0, 100 + 20 * f3 + rng.normal(0, 5, n))
    total = green + blue
    return pd.DataFrame({
        "lat": lats,
        "lon": lons,
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "green_wf": green,
        "blue_wf": blue,
        "total_wf": total,
    })


def test_spatial_block_partition_has_zero_overlap():
    cfg = load_config()
    df = _synthetic_dataset(n=240)
    bundle = prepare_target_partitions(
        cfg, df, "total_wf", split_mode="spatial_block", save_random_artifacts=False
    )
    assert set(bundle["idx_train"]).isdisjoint(set(bundle["idx_test"]))
    assert bundle["n_train"] + bundle["n_test"] == len(df)
    tr_blocks = set(bundle["blocks_train"])
    te_blocks = set(bundle["blocks_test"])
    assert tr_blocks.isdisjoint(te_blocks)
    # Training scaler must produce ~0 mean, ~1 std on X_train
    assert np.allclose(bundle["X_train"][["f1", "f2", "f3"]].mean().to_numpy(), 0.0, atol=1e-6)


def test_random_partition_preserves_disjoint_folds():
    cfg = load_config()
    df = _synthetic_dataset(n=240)
    bundle = prepare_target_partitions(
        cfg, df, "green_wf", split_mode="random", save_random_artifacts=False
    )
    assert set(bundle["idx_train"]).isdisjoint(set(bundle["idx_test"]))
    assert len(bundle["val_folds"]) == bundle["n_train"]
    assert set(np.unique(bundle["val_folds"])) == {0, 1, 2, 3, 4}


def test_assign_clusters_produces_valid_labels():
    cfg = load_config()
    df = _synthetic_dataset(n=240)
    bundle = prepare_target_partitions(
        cfg, df, "total_wf", split_mode="random", save_random_artifacts=False
    )
    feats = ["f1", "f2", "f3"]
    for method in ("kmeans", "hierarchical"):
        tr_cl, te_cl = assign_clusters(cfg, bundle["X_train"][feats], bundle["X_test"][feats], method)
        assert len(tr_cl) == bundle["n_train"]
        assert len(te_cl) == bundle["n_test"]
        assert set(np.unique(te_cl)).issubset(set(np.unique(tr_cl)))


def test_phase5_metrics_test_score_and_near_zero_handling():
    cfg = load_config()
    y_true = np.array([0.0, 5.0, 100.0, 200.0])
    y_pred = np.array([2.0, 10.0, 110.0, 180.0])
    m = compute_phase5_metrics(cfg, y_true, y_pred, n_train=16)
    assert m["n_train"] == 16
    assert m["n_test"] == 4
    assert m["n_excluded_from_MAPE"] == 1  # y_true == 0.0 excluded
    assert m["n_excluded_lt10"] == 2       # y_true 0.0 and 5.0 excluded in sensitivity check
    assert np.isclose(m["TestScore_prop"], 1.0 - m["MAPE_pct"] / 100.0)
    assert np.isclose(m["TestScore_pct"], 100.0 - m["MAPE_pct"])
    assert np.isclose(m["MAPE_ge10_pct"], 10.0)  # 10% error on 100 and 200


def test_prediction_frame_has_identifiers():
    idx = np.array([3, 7])
    coords = pd.DataFrame({"lat": [10.5, -20.25], "lon": [45.0, -60.5]})
    y_true = pd.Series([500.0, 800.0])
    y_pred = np.array([510.0, 790.0])
    cl = np.array([1, 2])
    df = make_prediction_frame(idx, coords, y_true, y_pred, cluster_labels=cl, split_label="test")
    assert list(df.columns) == ["row_id", "latitude", "longitude", "split", "cluster", "y_true", "y_pred"]
    assert len(df) == 2
