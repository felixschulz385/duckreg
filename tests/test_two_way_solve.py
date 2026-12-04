import numpy as np
import pytest

from duckreg.core.transformers.two_way_solve import demean_two_way


def _dummy_resid(a, b, X):
    D = np.column_stack([(a == i) for i in np.unique(a)] + [(b == j) for j in np.unique(b)[1:]]).astype(float)
    return X - D @ np.linalg.lstsq(D, X, rcond=None)[0]


@pytest.mark.parametrize("shape", ["staggered", "disconnected", "random"])
def test_matches_dummy_regression(shape):
    rng = np.random.default_rng(0)
    if shape == "staggered":
        start = rng.integers(0, 16, 80)
        a = np.repeat(np.arange(80), 5)
        b = (start[:, None] + np.arange(5)).ravel()
    elif shape == "disconnected":  # two blocks that never share a level
        a = np.repeat(np.arange(40), 6)
        b = rng.integers(0, 10, len(a)) + 10 * (a >= 20)
    else:
        a = rng.integers(0, 30, 600)
        b = rng.integers(0, 12, 600)
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    X = rng.standard_normal((len(a), 3)) + 1e6 * 0 + 0.5 * a[:, None]
    X[:, 2] += 1e7  # mean >> SD must not cost precision
    np.testing.assert_allclose(demean_two_way(a, b, X), _dummy_resid(a, b, X), atol=1e-6)


def test_absorbed_column_does_not_trip_guard():
    a = np.repeat(np.arange(10), 4)
    b = np.tile(np.arange(4), 10)
    X = np.column_stack([a * 1.0 + b, np.random.default_rng(1).standard_normal(40)])
    out = demean_two_way(a, b, X)
    assert np.abs(out[:, 0]).max() < 1e-10
