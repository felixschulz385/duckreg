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
NumpyDemeanTransformer
    Exact in-memory MAP using compact factor codes and vectorized reductions.
"""

from .base import FETransformer
from .iterative_demean import IterativeDemeanTransformer
from .mundlak import MundlakTransformer
from .numpy_demean import NumpyDemeanTransformer

__all__ = [
    "FETransformer",
    "IterativeDemeanTransformer",
    "MundlakTransformer",
    "NumpyDemeanTransformer",
]
