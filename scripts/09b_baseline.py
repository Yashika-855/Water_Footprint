#!/usr/bin/env python
"""Global (non-clustered) AdaBoost baseline across all targets (RQ2)."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import joblib
import pandas as pd

from src.config import load_config
from src.evaluation import compute_metrics
from src.models import make_model
from src.phase5_modeling import load_selected_features

if __name__ == "__main__":
    cfg = load_config()
    proc = Path(cfg["paths"]["processed"])
    selected_map = load_selected_features(cfg)
    rows = []
    for t in cfg["target"]["variables"].values():
        s = joblib.load(proc / f"split_{t}.joblib")
        top = selected_map[t]
        m = make_model(cfg).fit(s["X_train"][top], s["y_train"])
        metrics = compute_metrics(
            s["y_test"],
            m.predict(s["X_test"][top]),
            mape_as_percent=cfg["evaluation"]["mape_as_percent"],
            min_abs_true=float(cfg["evaluation"].get("mape_min_abs_true", 1e-6)),
        )
        rows.append({"target": t, "clustering": "none (global)", **metrics})
    out = pd.DataFrame(rows)
    out.to_csv(Path(cfg["paths"]["tables"]) / "baseline_global.csv", index=False)
    print(out.to_string(index=False))
