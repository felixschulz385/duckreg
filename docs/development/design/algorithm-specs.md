# Should we keep a library of algorithm definitions?

Date: 2026-12-25. Status: **decided.** The three pages of priority 1 are in [docs/algorithms/](../../algorithms/).

## Answer

**Yes, but a small one.** One page for each algorithm that exists in more than one version or has an exact statistical definition. About eight pages, written when we next change that algorithm, not all at once.

## Why it is worth it

- **We implement things twice.** Most methods exist in NumPy and in SQL. The definition of what both must compute is spread over docstrings, tests and old plans.
- **It has cost us.** The v0.6 audit found cases where one backend crashed or kept a regressor it should have dropped, because a tolerance was measured on the wrong scale. The v0.7 audit found the same centred OLS algebra written three times.
- **Statistical choices need a home.** Degrees of freedom, small-sample corrections and the order in which rows are dropped are decisions. A reader should not have to infer them from code.
- **It makes reviews and new features easier.** A page can be checked against the paper, and the code against the page.

## What it costs

A page that no longer matches the code is worse than none. The limits below are meant to prevent that:

- A page defines **what** is computed: formula, sample, degrees of freedom, tolerances, special cases. It does not describe SQL or function structure.
- Every page names the tests that check it. Each stated special case has a test.
- A pull request that changes the result of an algorithm changes its page.
- No page for anything a textbook formula and one library call cover, and none for the parser or the memory planner.

It cannot be the only basis: rounding behaviour and speed depend on the implementation. When page and code differ, that is a bug in one of them, and the comparison with `fixest` helps to decide which.

## Proposed pages

They live in `docs/algorithms/`, as a third part next to `guide/` and `development/`.

| Page | Implemented in | Priority |
|---|---|---|
| [Absorbing fixed effects](../../algorithms/absorption.md) | NumPy, SQL | written |
| [Variance: iid, HC, clustered, corrections](../../algorithms/variance.md) | NumPy, SQL | written |
| [Compression and sufficient statistics](../../algorithms/compression.md) | NumPy, SQL | written |
| Centred least squares | NumPy, SQL | 2 |
| Dropping collinear regressors | shared | 2 |
| [2SLS and first-stage F](../../algorithms/2sls.md) | NumPy, SQL | written |
| [Mediation effects and their variance](../../algorithms/mediation.md) | NumPy, SQL | written |
| Balanced-panel Mundlak | shared | 3 |

New estimators get their page first, then the code. The page on absorbing fixed effects replaced the older solver page, so that the method is described once.

## Template

```
# Name
Status, date, references (paper, equation numbers)
1. Purpose            one sentence
2. Definition         the estimator in matrix notation, symbols explained
3. Sample             which rows enter, in which order rows are dropped
4. Algorithm          pseudo-logic, independent of SQL or NumPy
5. Numerics           tolerances and the scale each one refers to
6. Special cases      e.g. one cluster, empty sample, nested effects, and the result
7. Differences        from fixest and pyfixest, with the reason
8. Checks             tests, reference packages
```

The [algorithm section for fixed effects](../../algorithms/absorption.md#4-algorithm) shows the intended level of detail.
