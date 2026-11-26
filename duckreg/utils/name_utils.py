"""
Centralized coefficient name building utilities.

This module provides functions to build consistent coefficient name lists
across different estimators, eliminating duplication and ensuring consistency.
"""

from typing import List, Tuple, Optional


def build_coef_name_lists(
    formula,
    fe_method: Optional[str] = "demean",
    include_intercept: bool = True,
    fe_cols: Optional[List[str]] = None,
    is_iv: bool = False,
    endogenous_vars: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Build coefficient name lists for display and SQL.

    Returns:
        Tuple of (display_names, sql_names).
    """
    display_names = []
    sql_names = []

    if include_intercept:
        display_names.append('Intercept')
        sql_names.append('1')

    if not is_iv:
        simple_covs = [var for var in formula.covariates if not var.is_intercept()]
        display_names.extend([var.display_name for var in simple_covs])
        sql_names.extend([var.sql_name for var in simple_covs])
        display_names.extend([inter.name for inter in getattr(formula, 'interactions', ())])
        sql_names.extend([inter.sql_name for inter in getattr(formula, 'interactions', ())])
    else:
        endogenous_set = set(endogenous_vars or [])
        for var in formula.covariates:
            if not var.is_intercept() and var.display_name not in endogenous_set:
                display_names.append(var.display_name)
                sql_names.append(var.sql_name)
        for inter in getattr(formula, 'interactions', ()):
            display_names.append(inter.name)
            sql_names.append(inter.sql_name)
        for var in formula.endogenous:
            display_names.append(var.display_name)
            sql_names.append(f"fitted_{var.sql_name}")

    return display_names, sql_names


__all__ = [
    'build_coef_name_lists',
]
