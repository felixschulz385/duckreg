"""Fixed-effects transformer package.

Transformers encapsulate data transformation logic for absorbing fixed effects,
decoupled from formula parsing and coefficient estimation.  They can be composed
into any estimator that needs FE absorption.

Available transformers
----------------------
FETransformer
    Abstract base class defining the transformer interface.
IterativeDemeanTransformer
    Absorbs FEs via the Method of Alternating Projections (MAP).
MundlakTransformer
    Adds fixed-effect means as regressors (balanced panels).
"""

from .base import FETransformer
from .iterative_demean import IterativeDemeanTransformer
from .mundlak import MundlakTransformer

__all__ = [
    "FETransformer",
    "IterativeDemeanTransformer",
    "MundlakTransformer",
]
