"""The engine contract. Its docstrings are the specification.

Rows stay in the engine; matrices and one row per group leave it. Missing means
NULL, None, NaN or NaT, everywhere. Operations never change their input frame.
Columns are addressed by term name, and any name works.

Each column has an *identity*, its value at ``prepare``, used wherever it is a
key (``keys``, ``by``), and a current *value* used in arithmetic, which
``subtract`` changes. Only numeric and boolean (0/1) columns have a value.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

INTERCEPT = "_intercept"  # reserved score column: the constant 1


class Frame:
    """Opaque to everyone but its engine, except ``cols`` and ``n_obs``."""

    def __init__(self, cols, n_obs, numeric, keys=None):
        self.cols, self.n_obs = tuple(cols), int(n_obs)
        self.numeric = frozenset(numeric)
        self.keys = None if keys is None else tuple(keys)  # None: not compressed

    def need(self, names, numeric=False, key=False):
        for name in names:
            if name not in self.cols:
                raise ValueError(f"no column {name!r} in the frame")
            if numeric and name not in self.numeric:
                raise ValueError(f"column {name!r} is not numeric")
            if key and self.keys is not None and name not in self.keys:
                raise ValueError(f"column {name!r} is not a key of the compressed frame")


@dataclass(frozen=True)
class Gram:
    n: int
    means: np.ndarray
    cross: np.ndarray  # cross[i, j] = sum (xi - mean_i)(xj - mean_j)


@dataclass(frozen=True)
class LevelTable:
    """One row per group. ``levels`` holds one identifier array per key."""

    keys: tuple
    levels: tuple
    n: np.ndarray
    values: np.ndarray  # (groups, columns)


@dataclass(frozen=True)
class Scores:
    """Score j = (col_j - center_j) * e, e = sum over ``resid`` of coef_c * (c - center_c).

    The column ``"_intercept"`` is the constant 1; centres default to 0. With
    ``leverage=B``, e is multiplied by (1 - h)^(-power), h = s' B s, s the
    centred score columns, and 1 - h is floored at 1e-10. power 0.5 is HC2, 1 HC3.
    """

    cols: tuple
    resid: dict
    centers: dict = field(default_factory=dict)
    leverage: np.ndarray | None = None
    power: float = 0.0


@dataclass(frozen=True)
class Meat:
    matrix: np.ndarray
    n_groups: int


def check_scores(frame, sides, by):
    if len(by) > 2:
        raise ValueError("at most two `by` columns")
    frame.need(by, key=True)
    for side in sides:
        score_cols = [c for c in side.cols if c != INTERCEPT]
        frame.need(score_cols, numeric=True, key=True)
        frame.need([c for c in side.resid if c != INTERCEPT], numeric=True)


def check_tables(frame, cols, tables):
    if frame.keys is not None:
        raise ValueError("cannot subtract from a compressed frame")
    frame.need(cols, numeric=True)
    for table in tables:
        frame.need(table.keys)
        rows = len(table.values)
        if table.values.shape != (rows, len(cols)) or any(len(lv) != rows for lv in table.levels):
            raise ValueError("table does not match the columns to subtract")
        if len(set(zip(*(lv.tolist() for lv in table.levels))) if table.keys else [()][:rows]) != rows:
            raise ValueError("table lists a level twice")


class Engine(Protocol):
    capabilities: frozenset  # from {"compress", "sql"}

    def prepare(self, relation, terms, sample, effects=()) -> Frame:
        """Evaluate ``terms`` on ``relation`` (native to the engine) and keep rows where:
        ``sample.where`` is true (SQL three-valued logic), every column used by a
        term is present, and every numeric term is finite. Then drop singletons
        of ``effects`` (term names): ``iterative`` until nothing changes,
        ``one_pass`` one pass over the effects in order.

        ``/`` is real division. Arithmetic is float64. ``log`` of a number <= 0,
        ``sqrt`` of a negative one and division by zero are missing, never an
        error. A term used as a key may have any type, and int64 stays exact. A
        ``sql`` node needs the ``sql`` capability (else NotImplementedError).
        Columns that only ``sql`` text reads are not checked for presence.
        """

    def compress(self, frame, keys, cols) -> Frame:
        """One row per distinct pattern of ``keys`` (identity and value). For the
        other ``cols`` it keeps group means and within-group cross-products,
        computed stably under large offsets, without rounding. ``gram``,
        ``group_sum`` and ``meat`` give the same answers as on ``frame``, counting
        observations. ``subtract``, a compressed ``compress``, and keys, score
        columns or ``by`` columns outside ``keys`` raise ValueError.
        """

    def gram(self, frame, cols) -> Gram:
        """Count, means and centred cross-products. Relative error at most 1e-10 on
        the scale sqrt(cross_ii cross_jj), also for mean 1e8 and sd 1. No rows:
        means are NaN, ``cross`` is zero.
        """

    def group_sum(self, frame, keys, cols) -> LevelTable:
        """Count and sums per observed combination of ``keys``; ``keys=()`` is one
        row of totals. Level identifiers are only identifiers, comparable between
        calls on frames from the same ``prepare``. Row order is free.
        """

    def subtract(self, frame, cols, tables) -> Frame:
        """A frame whose ``cols`` have, for every table, the ``values`` of the row's
        level subtracted (in one pass). ``keys=()`` subtracts a constant. A level
        missing from a table raises ValueError.
        """

    def meat(self, frame, left, right=None, by=()) -> Meat:
        """Sum of left_i right_i' over observations (``right=None``: ``left``). With
        one or two ``by`` columns, scores are summed per group (combination)
        first. ``n_groups`` is the number of groups, or of observations.
        """

    def drop(self, frame) -> None:
        """Free a frame; may be called twice."""
