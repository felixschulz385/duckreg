"""High-level API for compressed OLS regression.

This module provides the main entry point for users to run compressed OLS regressions
with support for fixed effects, instrumental variables, and various standard error methods.
It handles formula parsing, data source resolution, and estimator selection.
"""
import logging
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .core.loaders import make_source, row_count
from .core.session import remove_db_files
from .core.vcov import VcovSpec
from .estimators.base import SEMethod
from .utils.api import (
    FEMethod,
    _resolve_data_source,
    _scratch_db_path,
)

logger = logging.getLogger(__name__)


# ============================================================================
# High-level API
# ============================================================================

_ALLOWED_DEMEAN_KWARGS = (
    "max_iterations",
    "tolerance",
    "singleton_pruning",
    "fe_order",
    "drop_constant_variables",
)

_DEMEAN_DEFAULTS = {
    "max_iterations": 1000,
    "tolerance": 1e-8,
    "singleton_pruning": "iterative",
    "fe_order": "input",
    "drop_constant_variables": False,
}


def ols(
    formula: str,
    data: Any,
    vcov: Union[str, Dict] = SEMethod.HC1,
    fe_method: str = FEMethod.AUTO,
    remove_singletons: bool = True,
    subset: Optional[str] = None,
    cache_dir: Optional[str] = None,
    db_name: Optional[str] = None,
    engine: str = "auto",
    compression: Union[str, int, None] = "auto",
    retain_compressed: bool = False,
    resources: str = "auto",
    collin_tol: float = 1e-12,
    demean_kwargs: Optional[Dict[str, Any]] = None,
    ssc: Optional[Dict[str, Any]] = None,
    weights: Optional[str] = None,
    weights_type: str = "aweights",
    panel: Optional[str] = None,
    **kwargs,
) -> object:
    """Fit a least-squares model; the formula decides between OLS, 2SLS and mediation.

    Orchestrates the entire regression workflow:
    1. Parse the formula to extract outcomes, covariates, FE, IV, and clusters
    2. Resolve data source and database paths
    3. Select appropriate estimator based on model type (OLS, FE, IV, or mediation)
    4. Fit the model and compute standard errors

    Args:
        formula: Regression formula.  Supports the lfe/fixest pipe syntax::

            "y ~ x1 + x2 | fe1 + fe2 | endog ~ inst1 + inst2"

            Fixed effects are the 2nd pipe segment.
            Instrumental variables use ``endog ~ instruments`` in the last pipe
            segment, with or without parentheses.
            ``x:z`` is the product of the variables, ``x*z`` adds the variables
            themselves; both take more than two.
            ``i(f)``, ``i(f, x)`` and ``i(f, ref=2000)`` give one coefficient
            per level of ``f``; text columns are read as ``i(f)``.
            ``sunab(cohort, year)`` is the event study of Sun and Abraham (2021)
            for staggered treatment, with one coefficient per period relative to
            the treatment. ``fit.aggregate("att")`` gives the average effect on
            the treated. ``etwfe(cohort, year)`` is the same for extended two-way
            fixed effects (Wooldridge 2021): it compares with all untreated
            periods, and has effects from the treatment on only.
            The outcome ``lp(y, 0:5)`` gives local projections: one fit of
            ``f(y, h) - l(y)`` per horizon ``h``, see ``panel``. With
            ``lp(y, -3:5, clean=treated)`` the sample of each is the units
            treated at that time and those still untreated at the horizon.

        data: Data source.  Accepts a file path (str/Path) to a .parquet, .csv,
            .tsv, .json, .ndjson, .feather/.arrow file, a directory of .parquet
            files, an in-memory pandas/Polars/PyArrow DataFrame, or a DuckDB
            relation object.
        vcov: Standard error method.  Either a string (``'iid'``, ``'HC1'``,
            ``'HC2'``, ``'HC3'``, ``'none'``) or a formula with up to four
            terms::

                vcov = "~ state"               # one-way clustering
                vcov = "~ state + year"        # two-way clustering
                vcov = "~ firm^year + state"   # firm-year cells, or states

            ``{"CRV1": "state + year"}`` means ``"~ state + year"``.

            ``near(year, 3)`` allows errors to be correlated if the years are
            at most 3 apart, with the weight ``1 - d/4`` for a distance ``d``::

                vcov = "~ firm^near(year, 3)"  # Newey-West for panels
                vcov = "NW(3) ~ firm + year"   # the same
                vcov = "~ near(year, 3)"       # Driscoll-Kraay
                vcov = "DK(3) ~ year"          # the same

            With ``panel="~ firm + year"``, ``"NW(3)"`` and ``"DK(3)"`` are
            enough. Without a lag, as in ``"NW"`` and ``"DK"``, it is
            ``floor(T**0.25)`` for ``T`` periods.

            ``dist(lat, lon, 50)`` allows errors to be correlated if the
            places are at most 50 km apart::

                vcov = "~ dist(lat, lon, 50)"  # Conley
                vcov = "conley(50) ~ lat + lon"  # the same
                vcov = "~ dist(lat, lon, 50)^year + firm"  # with other terms

            ``near()`` and ``dist()`` are not for mediation.

            For ``'HC2'`` and ``'HC3'``, omnireg matches ``pyfixest`` by
            applying the ``N / (N - dfk)`` small-sample adjustment (unlike
            MacKinnon-White / R ``sandwich`` / ``statsmodels``).

        fe_method: Method for handling fixed effects (``'auto'``, ``'demean'``, or
            ``'mundlak'``).  When fixed effects are present, ``'auto'`` selects
            ``'demean'`` (iterative alternating projections / exact FE solver).
            ``'mundlak'`` supports 1-way and 2-way verified balanced panels.
        remove_singletons: Remove observations from singleton FE groups
            (default ``True``).
        subset: Condition that selects rows, as a formula or as SQL text::

                subset = "~ year >= 2000 & state %in% c('CA', 'NY')"
                subset = "year BETWEEN 2000 AND 2010"

            ``log()`` is the natural logarithm in a formula and has base 10 in SQL.
        cache_dir: Directory for DuckDB cache files.  Also accepts
            ``memory_limit`` and ``max_temp_directory_size`` as top-level
            keyword arguments.
        db_name: Path to a DuckDB database file.  A missing file is created and
            kept.  An existing file is never opened or changed: the fit uses a
            temporary database next to it, deleted afterwards.
        engine: Engine for the whole fit – ``'auto'`` (default; selects ``'memory'``
            when it fits the memory budget and falls back to ``'duckdb'``),
            ``'memory'``, or ``'duckdb'`` (out-of-core).
        compression: Compression setting for grouping duplicate strata:
            ``'auto'`` (default; samples up to 100k rows and chooses exact
            grouping vs no grouping without rounding), ``None`` (exact
            compression), non-negative integers (round continuous strata columns
            before grouping), or ``-1`` (disable compression entirely).
        retain_compressed: Retain compressed intermediate frame on the returned
            estimator (``df_compressed``).
        resources: Automatic DuckDB memory and temporary spill directory planning
            (``'auto'`` sizes memory and out-of-core scratch from data size and
            RAM limits; ``'off'`` leaves DuckDB defaults).
        collin_tol: Relative variance tolerance for dropping collinear or
            FE-absorbed regressors (default ``1e-12``).
        demean_kwargs: Optional dict of low-level FE solver options forwarded to
            the demean transformer: ``max_iterations`` (int, default ``1000``),
            ``tolerance`` (float, default ``1e-8``), ``singleton_pruning``
            (``"iterative"`` | ``"one_pass"``), ``fe_order``
            (``"input"`` | ``"ascending_groups"`` | ``"descending_groups"``),
            ``drop_constant_variables`` (bool, default ``False``). The last two
            have no effect any more.
        ssc: Small-sample correction, as a dict with any of these keys. The
            defaults are those of ``fixest`` and ``pyfixest``:

            * ``k_adj`` (``True``) – multiply the variance by ``(N-1)/(N-K)``,
              or by ``N/(N-K)`` for ``'HC1'`` to ``'HC3'``.
            * ``k_fixef`` (``"nonnested"``) – levels of the fixed effects in
              ``K``: all but those nested in clusters, ``"full"`` or ``"none"``.
            * ``G_adj`` (``True``) – multiply clustered variances by ``G/(G-1)``.
            * ``G_df`` (``"min"``) – with several cluster terms, ``G`` is the
              smallest number of clusters; ``"conventional"``: each its own.
        weights: Column with the weight of each row, ``"~ pop"``, or a
            transformation of one, ``"~ log(pop)"``. Rows with a missing weight
            or a weight of zero are dropped, the latter with a warning.
            ``fe_method='mundlak'`` does not support weights.
        weights_type: ``'aweights'`` (default): analytic weights, inverse to the
            variance of the error, for example the number of people behind a
            mean; only their relative size matters. ``'fweights'``: frequency
            weights, whole numbers; a row with weight 3 counts as three equal
            rows.
        panel: The unit and then the time, ``"~ firm + year"``. The formula can
            then use lags ``l(x, k)``, leads ``f(x, k)`` and differences
            ``d(x, k)``. A lag is the value at time ``t - k``, not ``k`` rows
            earlier, and it sees all rows of the data, also those that
            ``subset`` removes. The time must be whole numbers. The ``vcov``
            shorthands ``"NW"`` and ``"DK"`` also take their columns from here.
        **kwargs: DuckDB session and reproducibility settings:

            * ``threads`` (int) – number of DuckDB threads.
            * ``memory_limit`` (str) – e.g. ``"8GB"``.
            * ``max_temp_directory_size`` (str) – e.g. ``"20GB"``.
            * ``seed`` (int) – global random seed (default ``42``).

    Returns:
        Fitted estimator object with results. For several horizons in ``lp()``,
        a ``LocalProjections`` with these objects in ``fits`` and all
        coefficients in ``tidy()``.

    Examples:
        Basic OLS with two-way FE and heteroskedasticity-robust SEs::

            ols("y ~ x1 + x2 | unit + year", data=df)

        Cluster-robust SEs via *vcov*::

            ols("y ~ x1 + x2 | unit + year", data=df,
                vcov="~ unit")

        IV with fixest-style syntax::

            ols("y ~ x1 | unit + year | endog ~ z1 + z2", data=df)

        Difference-in-differences by local projections::

            ols("lp(y, -3:5, clean=treated) ~ d(treated) | year", data=df,
                panel="~ firm + year", vcov="~ firm").tidy()

        Mediation through ``m``::

            ols("y ~ x + via(m) | unit", data=df)

    """
    given = {**locals()}
    given.update(given.pop("kwargs"))
    logger.debug("=== omnireg START ===")

    if weights is not None and not isinstance(weights, str):
        raise TypeError(f"weights must be text such as '~ pop', got {type(weights).__name__}")

    if panel is not None and not isinstance(panel, str):
        raise TypeError(f"panel must be text such as '~ firm + year', got {type(panel).__name__}")

    if "se_method" in kwargs:
        raise TypeError("ols() no longer accepts 'se_method'; the argument is now called 'vcov'.")
    if "fitter" in kwargs or "demean_backend" in kwargs:
        raise TypeError(
            "ols() no longer accepts 'fitter' and 'demean_backend'. "
            "Use engine='auto', 'memory' or 'duckdb' for the whole fit."
        )
    if engine == "numpy":
        raise ValueError("engine='numpy' is now called engine='memory'")
    if engine not in {"auto", "memory", "duckdb"}:
        raise ValueError("engine must be 'auto', 'memory', or 'duckdb'")

    if isinstance(vcov, str) and vcov == "BS":
        raise ValueError(
            "Bootstrap standard errors are no longer supported. "
            "Use 'iid', 'HC1', 'HC2', 'HC3', or cluster-robust vcov values instead."
        )

    # ------------------------------------------------------------------
    # 1. Extract and validate DuckDB / resource / demeaning kwargs
    # ------------------------------------------------------------------
    threads = kwargs.pop("threads", None)
    memory_limit = kwargs.pop("memory_limit", None)
    max_temp_dir_size = kwargs.pop("max_temp_directory_size", None)
    seed = kwargs.pop("seed", 42)

    removed_kwargs = []
    for name in ("bootstrap", "round_strata", "n_jobs", "duckdb_kwargs", "n_bootstraps"):
        if name in kwargs:
            removed_kwargs.append(name)
            kwargs.pop(name)

    if removed_kwargs:
        raise TypeError(
            "ols() got unsupported legacy keyword argument(s): "
            + ", ".join(sorted(removed_kwargs))
        )

    legacy_demean = {
        name: kwargs.pop(name)
        for name in _ALLOWED_DEMEAN_KWARGS
        if name in kwargs
    }
    if legacy_demean:
        warnings.warn(
            f"Passing {sorted(legacy_demean)} directly to ols() is deprecated; "
            "pass them via demean_kwargs={...} instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    if kwargs:
        raise TypeError(
            f"ols() got unexpected keyword argument(s): {sorted(kwargs)}"
        )

    resolved_demean = dict(_DEMEAN_DEFAULTS)
    resolved_demean.update(legacy_demean)
    if demean_kwargs is not None:
        if not isinstance(demean_kwargs, dict):
            raise TypeError("demean_kwargs must be a dict or None")
        unknown_demean = set(demean_kwargs) - set(_ALLOWED_DEMEAN_KWARGS)
        if unknown_demean:
            raise TypeError(
                f"ols() got unexpected demean_kwargs key(s): {sorted(unknown_demean)}"
            )
        resolved_demean.update(demean_kwargs)

    # Build DuckDB config dict from extracted resource kwargs
    duckdb_kwargs: Dict[str, Any] = {}
    if threads is not None:
        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
            raise ValueError("threads must be a positive integer or None")
        duckdb_kwargs["threads"] = threads
    if memory_limit is not None:
        duckdb_kwargs["memory_limit"] = memory_limit
    if max_temp_dir_size is not None:
        duckdb_kwargs["max_temp_directory_size"] = max_temp_dir_size

    # ------------------------------------------------------------------
    # 2. Compression settings
    # ------------------------------------------------------------------
    if isinstance(compression, bool) or (
        compression != "auto" and compression is not None and not isinstance(compression, int)
    ):
        raise TypeError(
            f"compression must be 'auto', an integer, or None, got {type(compression)!r}"
        )
    if isinstance(compression, int) and compression < -1:
        raise ValueError(
            f"compression must be >= -1 or None, got {compression!r}"
        )

    # ------------------------------------------------------------------
    # 3. Parse formula
    # ------------------------------------------------------------------
    from .core.spec import from_formula, shifts
    from .estimators import DuckRegression, Duck2SLS, DuckFE
    from .utils.formula_parser import FormulaParser

    parsed_formula = FormulaParser().parse(formula)
    if len(parsed_formula.horizons) > 1:
        from .core.results import LocalProjections

        right = formula.partition("~")[2]
        fits = {}
        try:
            for horizon, outcome in zip(parsed_formula.horizons, parsed_formula.outcomes):
                fits[horizon] = ols(**{**given, "formula": f"{outcome.display_name} ~ {right}"})
        except Exception as exc:
            LocalProjections(fits).close()
            if type(exc) is ValueError:
                raise ValueError(f"{outcome.display_name}: {exc}") from exc
            raise
        return LocalProjections(fits)
    if len(parsed_formula.outcomes) > 1:
        raise NotImplementedError(
            "Multiple outcome variables (e.g. 'y1 + y2 ~ x') are not supported. "
            "Fit one outcome per ols() call."
        )
    fe_cols = parsed_formula.get_fe_names()
    has_iv = parsed_formula.has_instruments()

    logger.debug(
        f"Parsed: outcomes={parsed_formula.get_outcome_names()}, "
        f"covariates={parsed_formula.get_covariate_names()}, "
        f"fe={fe_cols}, cluster={parsed_formula.cluster}, "
        f"has_iv={has_iv}, engine={engine}"
    )

    # ------------------------------------------------------------------
    # 4. Resolve data source
    # ------------------------------------------------------------------
    # Never open a user's existing database: fit in a scratch file next to it.
    scratch_db = bool(db_name) and str(db_name) != ":memory:" and os.path.exists(db_name)
    if scratch_db:
        db_name = _scratch_db_path(Path(db_name).parent, str(db_name))
    resolved_db, table_name, obj_to_register = _resolve_data_source(
        data, cache_dir, db_name
    )
    source = make_source(table_name, obj_to_register, data)
    # a database the user asked for is always used
    read_directly = db_name is None and cache_dir is None
    _cleanup_db = scratch_db or bool(
        db_name is None and cache_dir is not None and resolved_db != ":memory:"
    )

    # Memory/disk plan: only large fits change (file-backed db, scratch dir, limits); user settings always win.
    resource_plan = None
    n_rows: Optional[int] = None
    if resources not in ("auto", "off"):
        raise ValueError("resources must be 'auto' or 'off'")
    if resources == "auto":
        from .utils.resources import plan_resources
        n_rows = row_count(source)
        if n_rows is None:
            n_rows = _count_rows(table_name)
        if n_rows:
            n_model_cols = (
                len(parsed_formula.get_outcome_names())
                + len(parsed_formula.get_covariate_names())
                + len(parsed_formula.mediators)
                + (
                    len(parsed_formula.get_endogenous_names()) + len(parsed_formula.get_instrument_names())
                    if has_iv
                    else 0
                )
                + (weights is not None)
            )
            if panel is not None:
                spec = from_formula(parsed_formula, vcov="iid", panel=panel)
                n_lags = len(shifts(spec)) + (3 if spec.lp and spec.lp.clean else 0)  # the column and two shifts
                if n_lags:  # a second table with the columns of the model, unit, time and lags
                    n_model_cols += n_model_cols + n_lags + 2
            resource_plan = plan_resources(
                n_rows, len(fe_cols), n_model_cols,
                user_memory_limit=memory_limit, user_threads=threads, user_max_temp=max_temp_dir_size,
                has_user_db=db_name is not None or cache_dir is not None)
            for key, value in resource_plan.duckdb_kwargs().items():
                duckdb_kwargs.setdefault(key, value)
            if resource_plan.db_name:
                resolved_db, _cleanup_db = resource_plan.db_name, True

    # ------------------------------------------------------------------
    # 5. Resolve FE method
    # ------------------------------------------------------------------
    resolved_fe_method = fe_method
    if fe_method == FEMethod.AUTO:
        resolved_fe_method = FEMethod.DEMEAN if fe_cols else None
    elif fe_cols and fe_method not in (FEMethod.DEMEAN, FEMethod.MUNDLAK):
        raise ValueError(
            f"With fixed effects, fe_method must be '{FEMethod.DEMEAN}', "
            f"'{FEMethod.MUNDLAK}', or '{FEMethod.AUTO}', got {fe_method!r}."
        )
    if resolved_fe_method == FEMethod.MUNDLAK and (has_iv or parsed_formula.has_mediators()):
        raise ValueError(
            "fe_method='mundlak' is supported only for fixed-effects OLS; "
            "use fe_method='demean'."
        )

    # ------------------------------------------------------------------
    # 6. Build VcovSpec (once at the API boundary)
    # ------------------------------------------------------------------
    no_vcov = isinstance(vcov, str) and vcov.strip() == "none"
    vcov_spec = None if no_vcov else VcovSpec.build(
        vcov=vcov, has_fixef=bool(fe_cols), is_iv=has_iv, ssc=ssc, panel=panel,
    )

    # ------------------------------------------------------------------
    # 7. Select and construct estimator
    # ------------------------------------------------------------------
    _common = dict(
        db_name=resolved_db,
        table_name=table_name,
        formula=parsed_formula,
        subset=subset,
        compression=compression,
        seed=seed,
        duckdb_kwargs=duckdb_kwargs or None,
        engine=engine,
        remove_singletons=remove_singletons,
        vcov_spec=vcov_spec,
        retain_compressed=retain_compressed,
        collin_tol=collin_tol,
        cleanup_db=_cleanup_db,
        weights=weights,
        weights_type=weights_type,
        panel=panel,
    )
    _demean_extra = resolved_demean

    try:
        # ── Mediation model (via(...) syntax) ────────────────────────────
        if parsed_formula.has_mediators():
            if has_iv:
                raise NotImplementedError(
                    "Combining mediation via(...) with instrumental variables is not supported."
                )
            from .estimators import DuckMediation

            # All non-intercept, non-mediator covariates (and interactions) are treated as exposures.
            med_vars = list(parsed_formula.mediators)
            med_names = [v.name for v in med_vars]
            exposure_names = [
                v.name for v in parsed_formula.covariates if not v.is_intercept()
            ] + [i.name for i in parsed_formula.interactions]

            # Resolve single cluster_col only for 1-way clustering; 2-way reads vcov_spec.cluster_vars.
            _cluster_col: Optional[str] = None
            if (
                vcov_spec is not None
                and vcov_spec.is_clustered
                and vcov_spec.cluster_vars
                and len(vcov_spec.cluster_vars) == 1
            ):
                _cluster_col = vcov_spec.cluster_vars[0]

            _med_fe_method = resolved_fe_method if fe_cols else None

            estimator = DuckMediation(
                db_name=resolved_db,
                table_name=table_name,
                outcome=parsed_formula.get_outcome_names()[0],
                exposures=exposure_names,
                mediators=med_names,
                fe_cols=fe_cols,
                fe_method=_med_fe_method,
                cluster_col=_cluster_col,
                vcov_spec=vcov_spec,
                engine=engine,
                subset=subset,
                seed=seed,
                remove_singletons=remove_singletons,
                duckdb_kwargs=duckdb_kwargs or None,
                formula=parsed_formula,
                retain_compressed=retain_compressed,
                collin_tol=collin_tol,
                cleanup_db=_cleanup_db,
                weights=weights,
                weights_type=weights_type,
                panel=panel,
                **_demean_extra,
            )

            if n_rows is not None:
                estimator._source_n_rows = n_rows

            try:
                estimator._source, estimator._read_directly = source, read_directly
                if resource_plan is not None:
                    estimator.metadata["resource_plan"] = resource_plan.reason
                    estimator._cleanup_temp_dir = resource_plan.temp_directory
                estimator.fit(vcov=vcov)
            except Exception:
                estimator.close()
                raise
            logger.debug("=== omnireg END (mediation) ===")
            return estimator

        if has_iv:
            estimator = Duck2SLS(
                **_common,
                method=resolved_fe_method or "demean",
                **_demean_extra,
            )
        elif fe_cols:
            fe_method_str = "mundlak" if resolved_fe_method == FEMethod.MUNDLAK else "iterative_demean"
            estimator = DuckFE(**_common, method=fe_method_str, **_demean_extra)
        else:
            estimator = DuckRegression(**_common)

        if n_rows is not None:
            estimator._source_n_rows = n_rows

        try:
            estimator._source, estimator._read_directly = source, read_directly
            if resource_plan is not None:
                estimator.metadata["resource_plan"] = resource_plan.reason
                estimator._cleanup_temp_dir = resource_plan.temp_directory
            estimator.fit(vcov=vcov)
        except Exception:
            estimator.close()
            raise

        logger.debug("=== omnireg END ===")
        return estimator
    except Exception:
        if _cleanup_db:
            remove_db_files(resolved_db)
        raise


def _count_rows(table_name: str) -> Optional[int]:
    """Row count for sizing, from a short-lived DuckDB connection."""
    try:
        import duckdb
        from .utils.resources import available_cpus
        threads = min(4, available_cpus())
        config = {"threads": threads, "memory_limit": f"{256 * threads}MB"}
        with duckdb.connect(":memory:", config=config) as con:
            return int(con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
    except Exception:
        return None
