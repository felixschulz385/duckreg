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

from .core.session import remove_db_files
from .core.vcov import VcovSpec
from .estimators.base import SEMethod
from .utils.api import (
    FEMethod,
    _resolve_data_source,
    _scratch_db_path,
    _DUCKDB_VIEW_NAME,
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


def duckreg(
    formula: str,
    data: Any,
    se_method: Union[str, Dict] = SEMethod.HC1,
    fe_method: str = FEMethod.AUTO,
    remove_singletons: bool = True,
    subset: Optional[str] = None,
    cache_dir: Optional[str] = None,
    db_name: Optional[str] = None,
    fitter: str = "auto",
    compression: Union[str, int, None] = "auto",
    demean_backend: str = "auto",
    retain_compressed: bool = False,
    resources: str = "auto",
    collin_tol: float = 1e-12,
    demean_kwargs: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> object:
    """High-level API for DuckReg regression with lfe/fixest-style formula.

    Orchestrates the entire regression workflow:
    1. Parse the formula to extract outcomes, covariates, FE, IV, and clusters
    2. Resolve data source and database paths
    3. Select appropriate estimator based on model type (OLS, FE, IV, or mediation)
    4. Fit the model and compute standard errors

    Args:
        formula: Regression formula.  Supports the lfe/fixest pipe syntax::

            "y ~ x1 + x2 | fe1 + fe2 | (endog ~ inst1 + inst2)"

            Fixed effects are the 2nd pipe segment.
            Instrumental variables use fixest-style ``(endog ~ instruments)``
            in the 3rd pipe segment.

        data: Data source.  Accepts a file path (str/Path) to a .parquet, .csv,
            .tsv, .json, .ndjson, .feather/.arrow file, a directory of .parquet
            files, an in-memory pandas/Polars/PyArrow DataFrame, or a DuckDB
            relation object.
        se_method: Standard error method.  Either a string (``'iid'``, ``'HC1'``,
            ``'HC2'``, ``'HC3'``, ``'none'``) or a dict specifying one-way or
            two-way cluster-robust SEs::

                se_method = {"CRV1": "state"}          # one-way clustering
                se_method = {"CRV1": "state + year"}   # two-way clustering

            For ``'HC2'`` and ``'HC3'``, duckreg matches ``pyfixest`` by
            applying the ``N / (N - dfk)`` small-sample adjustment (unlike
            MacKinnon-White / R ``sandwich`` / ``statsmodels``).

        fe_method: Method for handling fixed effects (``'auto'``, ``'demean'``, or
            ``'mundlak'``).  When fixed effects are present, ``'auto'`` selects
            ``'demean'`` (iterative alternating projections / exact FE solver).
            ``'mundlak'`` supports 1-way and 2-way verified balanced panels.
        remove_singletons: Remove observations from singleton FE groups
            (default ``True``).
        subset: SQL ``WHERE`` clause to filter data before estimation.
        cache_dir: Directory for DuckDB cache files.  Also accepts
            ``memory_limit`` and ``max_temp_directory_size`` as top-level
            keyword arguments.
        db_name: Path to a DuckDB database file.  A missing file is created and
            kept.  An existing file is never opened or changed: the fit uses a
            temporary database next to it, deleted afterwards.
        fitter: Estimation backend – ``'auto'`` (default; selects ``'numpy'`` when
            it fits the memory budget and falls back to ``'duckdb'``),
            ``'numpy'`` (in-memory), or ``'duckdb'`` (out-of-core).  OLS and
            fixed-effects fits run on one engine: DuckDB if ``fitter`` or
            ``demean_backend`` is ``'duckdb'``, else NumPy if either is ``'numpy'``.
        compression: Compression setting for grouping duplicate strata:
            ``'auto'`` (default; samples up to 100k rows and chooses exact
            grouping vs no grouping without rounding), ``None`` (exact
            compression), non-negative integers (round continuous strata columns
            before grouping), or ``-1`` (disable compression entirely).
        demean_backend: Fixed-effects demeaning backend – ``'auto'`` (default;
            selects ``'numpy'`` when projected working memory fits within the
            budget and ``'duckdb'`` otherwise), ``'numpy'`` (in-memory), or
            ``'duckdb'`` (out-of-core).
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
            ``drop_constant_variables`` (bool, default ``False``).
        **kwargs: DuckDB session and reproducibility settings:

            * ``threads`` (int) – number of DuckDB threads.
            * ``memory_limit`` (str) – e.g. ``"8GB"``.
            * ``max_temp_directory_size`` (str) – e.g. ``"20GB"``.
            * ``seed`` (int) – global random seed (default ``42``).

    Returns:
        Fitted estimator object with results.

    Examples:
        Basic OLS with two-way FE and heteroskedasticity-robust SEs::

            duckreg("y ~ x1 + x2 | unit + year", data=df)

        Cluster-robust SEs via *se_method* dict (no cluster in formula)::

            duckreg("y ~ x1 + x2 | unit + year", data=df,
                    se_method={"CRV1": "unit"})

        IV with fixest-style syntax::

            duckreg("y ~ x1 | unit + year | (endog ~ z1 + z2)", data=df)

    """
    logger.debug("=== duckreg START ===")

    if fitter not in {"auto", "numpy", "duckdb"}:
        raise ValueError("fitter must be 'auto', 'numpy', or 'duckdb'")
    if demean_backend not in {"auto", "numpy", "duckdb"}:
        raise ValueError("demean_backend must be 'auto', 'numpy', or 'duckdb'")

    if isinstance(se_method, str) and se_method == "BS":
        raise ValueError(
            "Bootstrap standard errors are no longer supported. "
            "Use 'iid', 'HC1', 'HC2', 'HC3', or cluster-robust se_method values instead."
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
            "duckreg() got unsupported legacy keyword argument(s): "
            + ", ".join(sorted(removed_kwargs))
        )

    legacy_demean = {
        name: kwargs.pop(name)
        for name in _ALLOWED_DEMEAN_KWARGS
        if name in kwargs
    }
    if legacy_demean:
        warnings.warn(
            f"Passing {sorted(legacy_demean)} directly to duckreg() is deprecated; "
            "pass them via demean_kwargs={...} instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    if kwargs:
        raise TypeError(
            f"duckreg() got unexpected keyword argument(s): {sorted(kwargs)}"
        )

    resolved_demean = dict(_DEMEAN_DEFAULTS)
    resolved_demean.update(legacy_demean)
    if demean_kwargs is not None:
        if not isinstance(demean_kwargs, dict):
            raise TypeError("demean_kwargs must be a dict or None")
        unknown_demean = set(demean_kwargs) - set(_ALLOWED_DEMEAN_KWARGS)
        if unknown_demean:
            raise TypeError(
                f"duckreg() got unexpected demean_kwargs key(s): {sorted(unknown_demean)}"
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
    from .estimators import DuckRegression, Duck2SLS, DuckFE
    from .utils.formula_parser import FormulaParser

    parsed_formula = FormulaParser().parse(formula)
    if len(parsed_formula.outcomes) > 1:
        raise NotImplementedError(
            "Multiple outcome variables (e.g. 'y1 + y2 ~ x') are not supported. "
            "Fit one outcome per duckreg() call."
        )
    fe_cols = parsed_formula.get_fe_names()
    has_iv = parsed_formula.has_instruments()

    logger.debug(
        f"Parsed: outcomes={parsed_formula.get_outcome_names()}, "
        f"covariates={parsed_formula.get_covariate_names()}, "
        f"fe={fe_cols}, cluster={parsed_formula.cluster}, "
        f"has_iv={has_iv}, fitter={fitter}"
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
        n_rows = _count_rows(data if obj_to_register is None else obj_to_register, table_name)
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
            )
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
    no_vcov = se_method in (SEMethod.NONE, "none")
    vcov_spec = None if no_vcov else VcovSpec.build(
        se_method=se_method, has_fixef=bool(fe_cols), is_iv=has_iv,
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
        fitter=fitter,
        remove_singletons=remove_singletons,
        vcov_spec=vcov_spec,
        retain_compressed=retain_compressed,
        demean_backend=demean_backend,
        collin_tol=collin_tol,
        cleanup_db=_cleanup_db,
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
                fitter=fitter,
                subset=subset,
                seed=seed,
                remove_singletons=remove_singletons,
                duckdb_kwargs=duckdb_kwargs or None,
                formula=parsed_formula,
                retain_compressed=retain_compressed,
                demean_backend=demean_backend,
                collin_tol=collin_tol,
                cleanup_db=_cleanup_db,
                **_demean_extra,
            )

            if n_rows is not None:
                estimator._source_n_rows = n_rows

            try:
                if obj_to_register is not None:
                    estimator.conn.register(_DUCKDB_VIEW_NAME, obj_to_register)

                if resource_plan is not None:
                    estimator.metadata["resource_plan"] = resource_plan.reason
                    estimator._cleanup_temp_dir = resource_plan.temp_directory
                estimator.fit(se_method=se_method)
            except Exception:
                estimator.close()
                raise
            logger.debug("=== duckreg END (mediation) ===")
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

        # For in-memory data sources, register the object as a DuckDB view, then fit.
        try:
            if obj_to_register is not None:
                estimator.conn.register(_DUCKDB_VIEW_NAME, obj_to_register)

            if resource_plan is not None:
                estimator.metadata["resource_plan"] = resource_plan.reason
                estimator._cleanup_temp_dir = resource_plan.temp_directory
            estimator.fit(se_method=se_method)
        except Exception:
            estimator.close()
            raise

        logger.debug("=== duckreg END ===")
        return estimator
    except Exception:
        if _cleanup_db:
            remove_db_files(resolved_db)
        raise


def _count_rows(data: Any, table_name: str) -> Optional[int]:
    """Row count for sizing: len() for frames, parquet metadata or short-lived DuckDB for files."""
    try:
        if not isinstance(data, (str, os.PathLike)):
            return len(data) if hasattr(data, "__len__") else None
        path_str = os.fspath(data)
        if path_str.lower().endswith(".parquet") and os.path.isfile(path_str):
            try:
                import pyarrow.parquet as pq
                return int(pq.ParquetFile(path_str).metadata.num_rows)
            except Exception:
                pass
        import duckdb
        from .utils.resources import available_cpus
        threads = min(4, available_cpus())
        config = {"threads": threads, "memory_limit": f"{256 * threads}MB"}
        with duckdb.connect(":memory:", config=config) as con:
            return int(con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
    except Exception:
        return None
