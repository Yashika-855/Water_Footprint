import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.phase4_selection import (collinear_pairs, drop_constant, prune_collinear,
                                  vif_table, xgb_table)


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    X = pd.DataFrame({
        "a": a,
        "a_copy": a + rng.normal(scale=0.01, size=n),      # near-duplicate of a
        "b": rng.normal(size=n),
        "noise": rng.normal(size=n),
        "const": 1.0,
    })
    y = 3 * X["a"] + 2 * X["b"] + rng.normal(scale=0.1, size=n)
    return X, y


def test_constant_columns_removed():
    X, _ = _data()
    out, const = drop_constant(X)
    assert const == ["const"] and "const" not in out.columns


def test_pruning_drops_the_weaker_copy():
    X, _ = _data()
    X, _ = drop_constant(X)
    kept, skipped = prune_collinear(X, ["a", "a_copy", "b", "noise"], n_keep=3, threshold=0.9)
    assert kept == ["a", "b", "noise"]
    assert skipped["a_copy"][0] == "a" and skipped["a_copy"][1] > 0.99


def test_pruning_respects_n_keep():
    X, _ = _data()
    X, _ = drop_constant(X)
    kept, _ = prune_collinear(X, ["a", "b", "noise", "a_copy"], n_keep=2, threshold=0.9)
    assert kept == ["a", "b"]


def test_collinear_pairs_and_vif():
    X, _ = _data()
    X, _ = drop_constant(X)
    pairs = collinear_pairs(X, list(X.columns), 0.9)
    assert len(pairs) == 1 and {pairs.iloc[0].feature_a, pairs.iloc[0].feature_b} == {"a", "a_copy"}
    v = vif_table(X, list(X.columns)).set_index("feature")["vif"]
    assert v["a"] > 100 and v["b"] < 2          # the duplicate pair inflates VIF, b does not


def test_selection_uses_only_the_rows_it_is_given():
    # the importance helper only ever sees the frame passed in (no hidden test data)
    X, y = _data()
    X, _ = drop_constant(X)
    cfg = {"feature_selection": {"xgb_params": {"n_estimators": 20, "max_depth": 3}},
           "project": {"random_state": 1}}
    imp = xgb_table(cfg, X.iloc[:200], y.iloc[:200])
    assert set(imp["feature"]) == set(X.columns)
    assert imp.set_index("feature")["xgb_importance"].idxmax() in {"a", "a_copy"}
