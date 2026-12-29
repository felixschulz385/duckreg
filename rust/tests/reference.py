"""Saved results of the former fitting core in Python, and their comparison with new fits.

`reference.json.gz` was written from the Python code at the commit that added this file.
"""

import gzip
import json
import os
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

STORE = Path(__file__).with_name("reference.json.gz")
_saved = json.loads(gzip.decompress(STORE.read_bytes())) if STORE.exists() else {}
_calls = Counter()


def equation(res) -> dict:
    return {
        "coef_names": list(res.coef_names),
        "coefficients": np.asarray(res.coefficients, dtype=float).ravel().tolist(),
        "vcov": None if res.vcov is None else np.asarray(res.vcov, dtype=float).tolist(),
        "n_obs": int(res.n_obs), "df_t": res.df_t, "se_type": res.se_type,
        "dropped_collinear": list(res.dropped_collinear),
    }


def report(fit) -> dict:
    """Everything a fit reports, as plain values."""
    med = getattr(fit, "mediation_results", None)
    out = equation(fit.results if med is None else med.outcome_result)
    out["dropped"] = list(fit.dropped_collinear)
    out["n_patterns"] = int(fit.n_compressed_rows)
    out["n_dropped_singletons"] = int(fit.n_rows_dropped_singletons or 0)
    out["fe_params"] = [int(v) for v in fit.get_vcov_fe_params()]
    out["vcov_meta"] = fit.vcov_meta
    if med is not None:
        out["mediators"] = {name: equation(res) for name, res in med.mediator_results.items()}
        out["effects"] = {
            key: value if value is None or key.endswith("names") else np.asarray(value).tolist()
            for key, value in vars(med.effects).items()
        }
    out["first_stage"] = {
        name: {**equation(stage.results), "instruments": list(stage.instrument_names), "f": stage.f_statistic}
        for name, stage in (getattr(fit, "first_stage", None) or {}).items()
    }
    if fit.retain_compressed:
        out["retained"] = {name: col.tolist() for name, col in fit.df_compressed.items()}
    return json.loads(json.dumps(out, default=lambda v: v.tolist()))


def run(fit, *args, **kw) -> dict:
    """The report of a fit with its warnings, or the text of its error."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = report(fit(*args, **kw))
        except (ValueError, RuntimeError) as exc:
            return {"error": str(exc)}
    return {**out, "warnings": sorted({str(w.message) for w in caught})}


def _data_check(df) -> list:
    numbers = df.select_dtypes("number").astype(float)
    return [len(df), float(np.nansum(np.where(np.isfinite(numbers), numbers, 0.0)))]


def _short(value):
    if isinstance(value, float):
        return float(f"{value:.13e}")
    if isinstance(value, dict):
        return {k: _short(v) for k, v in value.items()}
    return [_short(v) for v in value] if isinstance(value, list) else value


def reference(df, formula, fit=None, **kw) -> dict:
    """The saved result for this model in the running test."""
    test = os.environ["PYTEST_CURRENT_TEST"].split("::", 1)[1].rsplit(" (", 1)[0]
    call = f"{test} {formula} {json.dumps(kw, sort_keys=True)}"
    _calls[call] += 1
    key = f"{call} #{_calls[call]}"
    if "OMNIREG_RECORD" in os.environ:
        from test_trial import python_core

        with python_core():
            out = run(fit, formula, df, **kw)
        with open(f"{os.environ['OMNIREG_RECORD']}.{os.getpid()}", "a") as file:
            file.write(json.dumps([key, _short({**out, "data": _data_check(df)})]) + "\n")
        return out
    out = dict(_saved[key])
    np.testing.assert_allclose(_data_check(df), out.pop("data"), rtol=1e-9, err_msg="not the data of the reference")
    return out


def same(new, ref, rtol, atol, at="fit"):
    """Numbers agree within the tolerance and everything else exactly."""
    if isinstance(ref, dict):
        assert isinstance(new, dict), (at, new)
        if at.endswith("vcov_meta"):  # the former core named a few more things
            ref = {k: v for k, v in ref.items() if k in new or isinstance(v, float)}
        assert list(new) == list(ref) or at.endswith("vcov_meta") and set(new) == set(ref), (at, new, ref)
        for key, value in ref.items():
            same(new[key], value, rtol, atol, f"{at}.{key}")
    elif isinstance(ref, list) and ref and isinstance(ref[0], (float, list)) or isinstance(ref, float):
        np.testing.assert_allclose(np.array(new, dtype=float), np.array(ref, dtype=float), rtol=rtol, atol=atol,
                                   equal_nan=True, err_msg=at)
    else:
        assert new == ref, at
