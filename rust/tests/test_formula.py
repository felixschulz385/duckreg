"""Compare the Rust formula parser and model_spec builder with the saved Python parser results."""

import gzip
import json
import unicodedata
from pathlib import Path

import pytest

import omnireg._core as omnireg_core

STORE = Path(__file__).with_name("formulas.json.gz")


def _nfkc_only_diff(new_expr, ref_expr) -> bool:
    """Allow only the documented NFKC difference: Python rejects NFKC-normalised names as cols."""
    if new_expr == ref_expr:
        return True
    if isinstance(ref_expr, list) and ref_expr and ref_expr[0] == "sql":
        return _has_nfkc_col(new_expr)
    if isinstance(new_expr, list) and isinstance(ref_expr, list) and len(new_expr) == len(ref_expr):
        return all(_nfkc_only_diff(a, b) for a, b in zip(new_expr, ref_expr))
    return False


def _has_nfkc_col(expr) -> bool:
    if isinstance(expr, list) and expr:
        if expr[0] == "col" and len(expr) == 2 and isinstance(expr[1], str):
            return unicodedata.normalize("NFKC", expr[1]) != expr[1]
        return any(_has_nfkc_col(arg) for arg in expr[1:])
    return False


def _simplify_dep(raw_clusters: list[str]) -> tuple[list[dict], list[list[str]]]:
    deduped: list[list[str]] = []
    seen_sets: list[set[str]] = []
    for item in raw_clusters:
        parts = list(dict.fromkeys(p.strip() for p in item.split("^")))
        s = set(parts)
        if s not in seen_sets:
            deduped.append(parts)
            seen_sets.append(s)
    simplified = [
        parts for i, (parts, s) in enumerate(zip(deduped, seen_sets))
        if not any(j != i and sj.issubset(s) for j, sj in enumerate(seen_sets))
    ]
    cols = list(dict.fromkeys(c for term in simplified for c in term))
    return [{"name": c, "expr": ["col", c]} for c in cols], simplified


def _assert_spec_matches(new_spec: dict, ref_spec: dict, raw_opts: dict, context: str) -> None:
    raw_clusters = raw_opts.get("clusters", []) if raw_opts.get("vcov", "CRV1") == "CRV1" else []
    expected_clusters, expected_dep = _simplify_dep(raw_clusters)
    expected = dict(ref_spec)
    expected["clusters"] = expected_clusters
    expected["dependence"] = expected_dep
    expected["ssc"] = {"k_adj": True, "k_fixef": "nonnested", "G_adj": True, "G_df": "min"}
    if new_spec == expected:
        return
    # Check term-by-term and sample.where for NFKC-only differences
    assert set(new_spec) == set(expected), context
    for key in expected:
        nv, rv = new_spec[key], expected[key]
        if nv == rv:
            continue
        if key == "sample":
            assert nv["singletons"] == rv["singletons"], context
            assert _nfkc_only_diff(nv["where"], rv["where"]), f"{context} sample.where: {nv['where']} != {rv['where']}"
        elif key in ("outcomes", "exogenous", "endogenous", "instruments", "mediators", "effects", "clusters"):
            assert len(nv) == len(rv), f"{context}.{key}"
            for nt, rt in zip(nv, rv):
                assert nt["name"] == rt["name"], f"{context}.{key}"
                if nt["expr"] != rt["expr"]:
                    assert _nfkc_only_diff(nt["expr"], rt["expr"]), f"{context}.{key}: {nt} != {rt}"
        else:
            pytest.fail(f"{context}.{key}: {nv} != {rv}")


def test_parse_formula_and_model_spec_match_saved_corpus():
    cases = json.loads(gzip.decompress(STORE.read_bytes()))
    assert len(cases) >= 3000

    for idx, case in enumerate(cases):
        formula = case["formula"]
        opts = case["options"]
        ref_parse = case["parse"]
        ref_spec = case["spec"]

        # 1. parse_formula
        if "err" in ref_parse:
            err_type, err_msg = ref_parse["err"]
            err_msg = err_msg.replace(
                "Use se_method={'CRV1': 'cluster_var'} instead.",
                "Use vcov='~ cluster_var' instead.",
            ).replace(
                "Pre-compute lagged or lead columns in your dataset before calling omnireg.",
                "Write l(x) for a lag and f(x) for a lead, with panel='~ firm + year'.",
            )
            exc_cls = ValueError if err_type == "ValueError" else NotImplementedError
            with pytest.raises(exc_cls) as exc_info:
                omnireg_core.parse_formula(formula)
            assert str(exc_info.value) == err_msg, f"case #{idx} ({formula!r}) parse error mismatch"
        else:
            got_parse = json.loads(omnireg_core.parse_formula(formula))
            assert got_parse == ref_parse["ok"], f"case #{idx} ({formula!r}) parse mismatch"

        # 2. model_spec (translate old `clusters` option into vcov formula text)
        new_opts = {k: v for k, v in opts.items() if k != "clusters"}
        if opts.get("clusters"):
            vcov_opt = opts.get("vcov", "CRV1")
            if vcov_opt == "CRV1":
                new_opts["vcov"] = f"CRV1 ~ " + " + ".join(opts["clusters"])
            else:
                bad_opts = {**new_opts, "vcov": f"{vcov_opt} ~ " + " + ".join(opts["clusters"])}
                with pytest.raises(ValueError, match="cannot be combined with a formula"):
                    omnireg_core.model_spec(formula, json.dumps(bad_opts))
        opts_json = json.dumps(new_opts)
        if (opts.get("subset") or "").lstrip().startswith("~"):
            continue  # random SQL text in the corpus; a leading "~" now marks a formula
        if "err" in ref_spec:
            err_type, err_msg = ref_spec["err"]
            err_msg = err_msg.replace(
                "Use se_method={'CRV1': 'cluster_var'} instead.",
                "Use vcov='~ cluster_var' instead.",
            ).replace(
                "Pre-compute lagged or lead columns in your dataset before calling omnireg.",
                "Write l(x) for a lag and f(x) for a lead, with panel='~ firm + year'.",
            )
            exc_cls = ValueError if err_type == "ValueError" else NotImplementedError
            with pytest.raises(exc_cls) as exc_info:
                omnireg_core.model_spec(formula, opts_json)
            assert str(exc_info.value) == err_msg, f"case #{idx} ({formula!r}) spec error mismatch"
        else:
            got_spec = json.loads(omnireg_core.model_spec(formula, opts_json))
            _assert_spec_matches(got_spec, ref_spec["ok"], opts, f"case #{idx} ({formula!r}, {opts!r})")


def test_deep_nesting_does_not_overflow():
    deep_parens = "y ~ I(" + "(" * 400 + "x" + ")" * 400 + ")"
    spec = json.loads(omnireg_core.model_spec(deep_parens, "{}"))
    assert spec["exogenous"][0]["expr"][0] == "sql"
    deep_not = "y ~ I(" + "not " * 400 + "x)"
    spec2 = json.loads(omnireg_core.model_spec(deep_not, "{}"))
    assert spec2["exogenous"][0]["expr"][0] == "sql"
