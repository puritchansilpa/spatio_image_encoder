import numpy as np
import pytest

from spatio_image_encoder import causal_forward_fill, causal_savgol


def test_exact_on_quadratic():
    t = np.arange(30, dtype=float)
    x = 3 * t**2 - 2 * t + 1
    vel = causal_savgol(x, window=5, polyorder=2, deriv=1)
    acc = causal_savgol(x, window=5, polyorder=2, deriv=2)
    assert np.isnan(vel[:4]).all() and np.isnan(acc[:4]).all()
    np.testing.assert_allclose(vel[4:], 6 * t[4:] - 2, atol=1e-9)
    np.testing.assert_allclose(acc[4:], 6.0, atol=1e-9)


def test_output_never_depends_on_the_future():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 3))
    base = causal_savgol(x, window=7, polyorder=2, deriv=1)
    changed = x.copy()
    changed[30:] += 100.0
    after = causal_savgol(changed, window=7, polyorder=2, deriv=1)
    np.testing.assert_array_equal(base[:30], after[:30])
    assert not np.allclose(base[30:], after[30:])


def test_scipy_centred_filter_would_leak():
    """Documents the bug this module fixes: the centred filter uses later samples."""
    from scipy.signal import savgol_filter

    x = np.zeros(20)
    changed = x.copy()
    changed[10] = 1.0
    leaked = savgol_filter(changed, 5, 2, deriv=1)[8] != savgol_filter(x, 5, 2, deriv=1)[8]
    assert leaked
    assert causal_savgol(changed, 5, 2, 1)[8] == causal_savgol(x, 5, 2, 1)[8]


def test_short_series_is_all_nan():
    assert np.isnan(causal_savgol(np.arange(3.0), window=5, polyorder=2, deriv=1)).all()


def test_rejects_bad_orders():
    with pytest.raises(ValueError):
        causal_savgol(np.arange(10.0), window=3, polyorder=3, deriv=1)
    with pytest.raises(ValueError):
        causal_savgol(np.arange(10.0), window=5, polyorder=1, deriv=2)


def test_forward_fill_is_causal():
    x = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, np.nan], [5.0, 4.0]])
    filled = causal_forward_fill(x, fill_value=np.array([-1.0, -2.0]))
    expected = np.array([[-1.0, 1.0], [2.0, 1.0], [2.0, 1.0], [5.0, 4.0]])
    np.testing.assert_array_equal(filled, expected)
