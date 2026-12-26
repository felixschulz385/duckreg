"""The engine contract. Its docstrings are the specification.

Rows stay in the engine; matrices and one row per group leave it. Missing means
NULL, None, NaN or NaT, everywhere. Operations never change their input frame
except ``absorb``, which takes over and drops its input frame.
Columns are addressed by term name, and any name works.

Each column has an *identity*, its value at ``prepare``, used wherever it is a
key (``keys``, ``by``), and a current *value* used in arithmetic, which
``subtract`` and ``absorb`` change. Only numeric and boolean (0/1) columns have
a value.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

INTERCEPT = "_intercept"  # reserved score column: the constant 1


class Frame:
    """Opaque to everyone but its engine, except ``cols``, ``n_obs`` and ``dropped``."""

    def __init__(self, cols, n_obs, numeric, keys=None, group_keys=(), dropped=None):
        self.cols = tuple(cols)
        self._n_obs = None if n_obs is None else int(n_obs)
        self.numeric = frozenset(numeric)
        self.keys = None if keys is None else tuple(keys)  # None: not compressed
        self.group_keys = frozenset(group_keys)
        self.dropped = {"nonfinite": 0, "singletons": 0} if dropped is None else dict(dropped)

    @property
    def n_obs(self):
        return self._n_obs

    @property
    def n_patterns(self):
        return self.n_obs

    def need(self, names, numeric=False, key=False, group=False):
        for name in names:
            if name not in self.cols:
                raise ValueError(f"no column {name!r} in the frame")
            if numeric and name not in self.numeric:
                raise ValueError(f"column {name!r} is not numeric")
            if key and self.keys is not None and name not in self.keys:
                raise ValueError(f"column {name!r} is not a key of the compressed frame")
            if group and name not in self.group_keys:
                raise ValueError(f"column {name!r} is not a grouping key of the frame")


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


@dataclass(frozen=True)
class Absorbed:
    """Result of ``Engine.absorb``."""

    frame: Frame
    levels: dict
    redundant: frozenset
    ss_before: dict
    iterations: int
    method: str
    converged: bool = True


def check_scores(frame, sides, by):
    by = tuple(tuple(g) for g in by)
    for g in by:
        if len(g) > 2:
            raise ValueError("at most two `by` columns per grouping")
        frame.need(g, group=True)
    for side in sides:
        score_cols = [c for c in side.cols if c != INTERCEPT]
        frame.need(score_cols, numeric=True, key=True)
        frame.need([c for c in side.resid if c != INTERCEPT], numeric=True)
    return by


def check_tables(frame, cols, tables):
    if frame.keys is not None:
        raise ValueError("cannot subtract from a compressed frame")
    frame.need(cols, numeric=True)
    for table in tables:
        frame.need(table.keys, group=True)
        rows = len(table.values)
        if table.values.shape != (rows, len(cols)) or any(len(lv) != rows for lv in table.levels):
            raise ValueError("table does not match the columns to subtract")
        if len(set(zip(*(lv.tolist() for lv in table.levels))) if table.keys else [()][:rows]) != rows:
            raise ValueError("table lists a level twice")


class Engine(Protocol):
    capabilities: frozenset  # from {"compress", "sql", "absorb"}

    def prepare(self, relation, terms, sample, effects=(), keys=()) -> Frame:
        """Evaluate ``terms`` on ``relation`` (native to the engine) and keep rows where:
        ``sample.where`` is true (SQL three-valued logic), every source column used
        by a term is present (and finite if float), and every numeric term is finite.
        Then drop singletons of ``effects`` (term names): ``iterative`` repeats passes
        until nothing changes; ``one_pass`` checks all effects together in one pass.

        Only names declared in ``effects`` or ``keys`` can group rows later
        (``group_sum``, ``count_groups``, ``subtract`` tables, ``meat(..., by=...)``,
        ``compress(..., by=...)``); anything else raises ValueError. A term can be
        a key and numeric at once. ``n_obs`` is found when first needed and kept.
        ``frame.dropped`` holds ``{"nonfinite": ..., "singletons": ...}``; ``nonfinite``
        counts rows passing ``where`` and source-column checks where a numeric term
        is not finite (counted only when some numeric term is more than a plain column).

        ``/`` is real division. Arithmetic is float64. ``log`` of a number <= 0,
        ``sqrt`` of a negative one and division by zero are missing, never an
        error. A term used as a key may have any type, and int64 stays exact. A
        ``sql`` node needs the ``sql`` capability (else NotImplementedError); any
        columns listed on the ``sql`` node are checked for presence/finiteness.
        """

    def compress(self, frame, keys, cols, by=(), digits=None) -> Frame:
        """One row per distinct pattern of ``keys`` and ``by``. ``keys`` are grouped by
        their current value, rounded to ``digits`` first if given (that rounded value
        then becomes their value). ``by`` are grouped by identity, are never rounded,
        and are the only names usable as ``by`` in ``meat``, ``group_sum`` and
        ``count_groups`` afterwards. A name may be in both. For ``cols`` it keeps
        group means and within-group cross-products, computed stably under large
        offsets. ``gram``, ``group_sum`` and ``meat`` give the same answers as on
        ``frame`` (when ``digits=None``), counting observations. ``subtract``, a
        compressed ``compress``, and score columns outside ``keys`` raise ValueError.
        """

    def gram(self, frame, cols) -> Gram:
        """Count, means and centred cross-products; delivers ``n_obs`` without a
        separate scan. Relative error at most 1e-10 on the scale sqrt(cross_ii cross_jj),
        also for mean 1e8 and sd 1. Constant columns (MIN = MAX and zero within-group
        spread) get exactly zero in ``cross``. No rows: means are NaN, ``cross`` is zero.
        """

    def count_groups(self, frame, keys) -> int:
        """Number of observed combinations of ``keys``, computed in the engine without
        returning levels to Python. ``keys=()`` returns 1 if ``n_obs > 0`` else 0.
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

    def meat(self, frame, left, right=None, by=((),)) -> tuple[Meat, ...]:
        """Tuple of ``Meat``, one per grouping in ``by``. For each grouping,
        sum of left_i right_i' over observations (``right=None``: ``left``), or with
        ``by`` columns, scores summed per group (combination) first. ``n_groups`` is
        the number of groups, or of observations for ``()``.
        """

    def drop(self, frame) -> None:
        """Free a frame; may be called twice."""

    def patterns(self, frame) -> dict:
        """Return pattern arrays for a compressed or uncompressed frame:
        ``{"n": int64 array, "values": {col: array}, "by": {key: array}, "within": {col: float64 array}}``.
        ``values`` holds current values (group means for non-key numeric columns when compressed);
        ``by`` holds original identity arrays for ``frame.group_keys``; ``within`` holds
        within-pattern sums of squares for non-key numeric columns (zeros when uncompressed).
        """

    def absorb(
        self,
        frame,
        effects,
        cols,
        *,
        max_iterations=1000,
        tolerance=1e-8,
        order="input",
        drop_constant=False,
    ) -> Absorbed:
        """Absorb fixed effects ``effects`` out of ``cols``. Optional capability
        ``"absorb"``. Takes over and drops the input ``frame`` (on errors too).
        """
