"""Parity checks for the optional C++ terrain kernels."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ugv_traversability import features  # noqa: E402


def _grid():
    rng = np.random.default_rng(19)
    y, x = np.mgrid[:31, :47]
    h = 0.13 * x * 0.05 - 0.07 * y * 0.05
    h = h.astype(np.float64) + rng.normal(0.0, 0.002, h.shape)
    h[8:12, 14:19] += 0.075
    h[2, 2] += 1.0
    h[::6, ::7] = np.nan
    return h


@pytest.mark.parametrize('trim', [0, 1])
def test_native_gradient_and_step_match_numpy_fallback(monkeypatch, trim):
    native = pytest.importorskip('ugv_traversability._terrain_native')
    h = _grid()
    res, k, q = 0.05, 2, 3

    monkeypatch.setattr(features, '_terrain_native', None, raising=False)
    gx_ref, gy_ref = features.robust_gradient(h, res, k * res, q)
    step_ref = features.step_heights(h, res, k * res, gx_ref, gy_ref, trim=trim)

    gx, gy = native.robust_gradient(h, res, k, q)
    step = native.step_heights(h, res, k, gx, gy, trim)
    np.testing.assert_allclose(gx, gx_ref, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(gy, gy_ref, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(step, step_ref, rtol=0, atol=1e-12, equal_nan=True)
