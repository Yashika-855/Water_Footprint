import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import xarray as xr

from src.grids import coarsen_grid


def _grid(vals, step=1.0):
    n, m = vals.shape
    return xr.DataArray(vals, dims=("lat", "lon"), name="x",
                        coords={"lat": np.arange(n) * step, "lon": np.arange(m) * step})


def test_block_mean_ignores_nan():
    v = np.ones((4, 4)); v[0, 0] = np.nan
    out = coarsen_grid(_grid(v), 2, "mean")
    assert out.shape == (2, 2)
    assert np.isfinite(out.values).all() and np.allclose(out.values, 1.0)


def test_all_nan_block_stays_nan():
    v = np.ones((4, 4)); v[:2, :2] = np.nan
    out = coarsen_grid(_grid(v), 2, "mean")
    assert np.isnan(out.values[0, 0]) and np.isfinite(out.values[1, 1])


def test_block_centre_coordinates():
    out = coarsen_grid(_grid(np.ones((4, 4))), 2)
    assert out.lat.values.tolist() == [0.5, 2.5] and out.lon.values.tolist() == [0.5, 2.5]
