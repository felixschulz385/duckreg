"""Tests for significance star formatting."""

import pytest

from duckreg.utils.summary import significance_stars


@pytest.mark.parametrize(
    ("p_val", "expected"),
    [
        (0.0, "***"),
        (0.0005, "***"),
        (0.000999, "***"),
        (0.001, "**"),
        (0.009999, "**"),
        (0.01, "*"),
        (0.049999, "*"),
        (0.05, "."),
        (0.099999, "."),
        (0.10, ""),
        (0.5, ""),
        (1.0, ""),
        (None, ""),
        (float("nan"), ""),
        (float("inf"), ""),
    ],
)
def test_significance_stars(p_val, expected):
    assert significance_stars(p_val) == expected
