"""The border to other languages: plain data in, plain data out.

R calls :func:`fit` through ``reticulate``. Only text, numbers and Arrow tables cross,
and the result needs no Python afterwards. See ``docs/development/design/r-package.md``.
"""

import os
import warnings
from typing import Any, Dict

import numpy as np

from .api import ols


def fit(formula: str, data: Any, **options) -> Dict[str, Any]:
    """Fit ``ols(formula, data, **options)`` and return dictionaries, lists, text and numbers only.

    Args:
        formula: Formula as text, as in :func:`omnireg.ols`.
        data: File path or Arrow table. Data frames are refused: a missing integer from R
            arrives in pandas as an ordinary number and gives wrong results.
        **options: Options of :func:`omnireg.ols`.

    Returns:
        The model's ``as_dict()``, with two entries added:

        * ``coefficients``: estimates and variance matrix. For mediation, those of the
          outcome equation.
        * ``warnings``: list of the warnings raised during the fit.
    """
    if not isinstance(data, (str, os.PathLike)) and type(data).__module__.partition(".")[0] != "pyarrow":
        raise TypeError(f"data must be a file path or an Arrow table, got {type(data).__name__}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ols(formula, data, **options)
        try:
            out = {**model.as_dict(), "coefficients": model.results.to_dict()}
        finally:
            model.close()
    out["warnings"] = [
        str(w.message) for w in caught
        if not issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning, ResourceWarning))
    ]
    return _plain(out)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot pass {type(value).__name__} to another language")
