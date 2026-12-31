from __future__ import annotations

import numpy as np
import pandas as pd

from omnireg import ols


def make_fe_regression_panel(
    *,
    n_pixels: int,
    n_years: int,
    n_countries: int = 20,
    n_soil: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    panel = pd.MultiIndex.from_product(
        [np.arange(n_pixels), np.arange(2010, 2010 + n_years)],
        names=["pixel_id", "year"],
    ).to_frame(index=False)

    panel["country"] = (panel["pixel_id"] % n_countries).astype(int)
    soil_by_pixel = rng.integers(0, n_soil, size=n_pixels)
    panel["soil_type"] = soil_by_pixel[panel["pixel_id"]]

    pixel_fe = rng.standard_normal(n_pixels) * 2.0
    year_fe = rng.standard_normal(n_years) * 1.5
    country_fe = rng.standard_normal(n_countries)
    soil_fe = rng.standard_normal(n_soil) * 0.8

    n_obs = len(panel)
    panel["rainfall"] = rng.standard_normal(n_obs) * 10 + 100
    panel["ntl_harm"] = (
        0.5 * panel["rainfall"]
        + pixel_fe[panel["pixel_id"]]
        + year_fe[panel["year"] - 2010]
        + rng.standard_normal(n_obs) * 5
    )

    ov = rng.standard_normal(n_obs) * 2
    panel["modis_median"] = (
        0.8 * panel["ntl_harm"]
        + pixel_fe[panel["pixel_id"]] * 1.2
        + year_fe[panel["year"] - 2010] * 0.8
        + country_fe[panel["country"]] * 0.6
        + soil_fe[panel["soil_type"]] * 0.5
        + 0.5 * ov
        + 0.3 * panel["ntl_harm"] * ov / 10
        + rng.standard_normal(n_obs)
    )
    panel["exog_control"] = rng.standard_normal(n_obs) * 3
    return panel.reset_index(drop=True)


def make_unbalanced_panel(
    balanced: pd.DataFrame,
    *,
    fe_dims: list[str],
    drop_frac: float = 0.25,
    seed: int = 99,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    panel = balanced.loc[rng.random(len(balanced)) >= drop_frac].copy()
    panel = panel.reset_index(drop=True)

    changed = True
    while changed:
        changed = False
        for dim in fe_dims:
            counts = panel.groupby(dim)[dim].transform("count")
            before = len(panel)
            panel = panel.loc[counts > 1].reset_index(drop=True)
            if len(panel) < before:
                changed = True
    return panel


def make_iv_panel_data(
    *,
    n_firms: int = 80,
    n_years: int = 8,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    panel = pd.MultiIndex.from_product(
        [np.arange(n_firms), np.arange(2010, 2010 + n_years)],
        names=["firm_id", "year"],
    ).to_frame(index=False)

    firm_fe = rng.standard_normal(n_firms)
    n_obs = len(panel)
    panel["x"] = rng.standard_normal(n_obs)
    panel["z"] = rng.standard_normal(n_obs)
    panel["endog"] = 0.8 * panel["z"] + rng.standard_normal(n_obs) * 0.5
    panel["y"] = (
        2.0 * panel["endog"]
        + panel["x"]
        + firm_fe[panel["firm_id"]]
        + rng.standard_normal(n_obs) * 0.5
    )
    return panel


def pyfixest_vcov(vcov: str):
    return {"CRV1": "country"} if vcov == "CRV1" else vcov


def omnireg_vcov(vcov: str):
    return {"CRV1": "country"} if vcov == "CRV1" else vcov


def pyfixest_coef_se(fit, var: str, has_iv: bool):
    if has_iv:
        tidy = fit.tidy()
        return float(tidy.loc[var, "Estimate"]), float(tidy.loc[var, "Std. Error"])
    return float(fit.coef().loc[var]), float(fit.se().loc[var])


def omnireg_coef_se(model, var: str = "ntl_harm"):
    return float(model.coef().loc[var]), float(model.se().loc[var])


def assert_coef_near_true(
    estimate: float,
    truth: float,
    *,
    rtol: float,
    atol: float = 1e-6,
    label: str,
) -> None:
    np.testing.assert_allclose(
        estimate,
        truth,
        rtol=rtol,
        atol=atol,
        err_msg=f"true-coef mismatch: {label}",
    )


def assert_coef_se_close(
    omnireg_coef: float,
    pyfixest_coef: float,
    omnireg_se: float,
    pyfixest_se: float,
    *,
    coef_rtol: float,
    se_rtol: float,
    label: str,
) -> None:
    np.testing.assert_allclose(
        omnireg_coef,
        pyfixest_coef,
        rtol=coef_rtol,
        atol=1e-6,
        err_msg=f"coef mismatch: {label}",
    )
    np.testing.assert_allclose(
        omnireg_se,
        pyfixest_se,
        rtol=se_rtol,
        atol=1e-6,
        err_msg=f"SE mismatch: {label}",
    )


def transform_frame(n=600, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "g": r.integers(0, 20, n),
        "x": r.uniform(1, 5, n),
        "z": r.normal(size=n),
        "w": r.normal(size=n),
    })
    df["m"] = np.exp(0.2 * df.x + 0.3 * r.normal(size=n))
    df["y"] = 1 + df.x + np.log(df.x) + 0.5 * df.m + df.x * df.z + r.normal(size=n)
    return df


def lstsq_slopes(y, cols, g=None):
    """lstsq slopes; with groups, within-transformed, else with intercept."""
    X = np.column_stack(cols).astype(float)
    y = np.asarray(y, dtype=float)
    if g is None:
        return np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0]
    d = pd.DataFrame(np.c_[y, X])
    d = (d - d.groupby(np.asarray(g)).transform("mean")).to_numpy()
    return np.linalg.lstsq(d[:, 1:], d[:, 0], rcond=None)[0]


def standard_errors(df, formula="y ~ x", **kw):
    return ols(formula, data=df, **kw).se().to_numpy()


def discrete_frame(n, seed=4):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "q": r.integers(1, 6, n),
        "d": r.integers(0, 2, n),
        "c": r.uniform(1, 2, n),
        "cl": r.integers(0, 30, n),
    })
    df["y"] = np.log(df.q) + df.d + r.normal(size=n)
    return df


def fe_frame():
    rng = np.random.default_rng(3)
    n = 800
    g, t = rng.integers(1, 9, n), rng.integers(0, 5, n)
    df = pd.DataFrame({"g": g, "t": t, "z": rng.normal(size=n), "m": rng.normal(size=n)})
    df["x"] = df.z + 0.3 * g + rng.normal(size=n)
    df["y"] = df.x + 0.5 * df.m + g + 0.2 * t + rng.normal(size=n)
    return df.assign(lg=np.log(g), big=(g > 3).astype(int), mod=g % 3)
