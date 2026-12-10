"""Measures and tests of convergence.

σ-convergence (this module, first part): the cross-country dispersion of
wages falls over time. Dispersion is measured in several ways, because
each measure has different properties:

* ``sigma``  standard deviation of log wages; scale-free and the standard
  measure in the convergence literature (Sala-i-Martin, 1996);
* ``coefficient_of_variation``  standard deviation divided by the mean;
  also scale-free, but computed on levels;
* ``gini``  mean absolute difference between all pairs, relative to twice
  the mean; bounded in [0, 1) and less sensitive to the extremes;
* ``max_min_ratio``  richest divided by poorest; intuitive but depends on
  only two countries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sigma(values: np.ndarray | pd.Series, weights: np.ndarray | pd.Series | None = None) -> float:
    """Standard deviation of log values (population formula, ddof = 0).

    With ``weights`` (e.g. population), countries count in proportion to
    their weight: sqrt(sum w_i (ln x_i - m)^2 / sum w_i), m the weighted mean.
    """
    logs = np.log(np.asarray(values, dtype=float))
    if weights is None:
        return float(np.std(logs))
    w = np.asarray(weights, dtype=float)
    mean = np.average(logs, weights=w)
    return float(np.sqrt(np.average((logs - mean) ** 2, weights=w)))


def coefficient_of_variation(values: np.ndarray | pd.Series) -> float:
    """Standard deviation over mean (population formula)."""
    x = np.asarray(values, dtype=float)
    return float(np.std(x) / np.mean(x))


def gini(values: np.ndarray | pd.Series) -> float:
    """Gini coefficient: sum_i sum_j |x_i - x_j| / (2 n^2 mean).

    Computed in O(n log n) from the sorted values using the identity
    sum_i sum_j |x_i - x_j| = 2 sum_i (2i - n - 1) x_(i), i = 1..n.
    """
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    ranks = np.arange(1, n + 1)
    return float(np.sum((2 * ranks - n - 1) * x) / (n**2 * np.mean(x)))


def max_min_ratio(values: np.ndarray | pd.Series) -> float:
    """Largest value divided by the smallest."""
    x = np.asarray(values, dtype=float)
    return float(x.max() / x.min())


DISPERSION_MEASURES = {
    "sigma (sd of logs)": sigma,
    "coefficient of variation": coefficient_of_variation,
    "Gini": gini,
    "max / min": max_min_ratio,
}


def dispersion_table(wide: pd.DataFrame) -> pd.DataFrame:
    """Every dispersion measure for every row of ``wide`` (rows = years, columns = countries)."""
    return pd.DataFrame(
        {name: wide.apply(func, axis=1) for name, func in DISPERSION_MEASURES.items()}
    )


def bootstrap_sigma_change(
    wide: pd.DataFrame,
    start: int,
    end: int,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Bootstrap distribution of sigma(end) - sigma(start).

    Countries (columns) are resampled with replacement; the same resampled
    set is used for both years, so the change is measured on a consistent
    group of countries (a *paired* bootstrap).
    """
    rng = np.random.default_rng(seed)
    logs = np.log(wide.loc[[start, end]].to_numpy(dtype=float))  # shape (2, n)
    n = logs.shape[1]
    idx = rng.integers(0, n, size=(n_resamples, n))
    sample = logs[:, idx]                       # shape (2, n_resamples, n)
    sigmas = sample.std(axis=2)                 # shape (2, n_resamples)
    return sigmas[1] - sigmas[0]


def percentile_interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile confidence interval of a bootstrap distribution."""
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(draws, [tail, 100 - tail])
    return float(low), float(high)


# ---------------------------------------------------------------------------
# β-convergence: poorer countries grow faster.
#
# If log wages approach a common steady state at a constant rate lambda,
#     d ln w / dt = -lambda (ln w - ln w*),
# then ln w_T - ln w* = exp(-lambda T) (ln w_0 - ln w*), and the average
# growth g = (ln w_T - ln w_0) / T is linear in ln w_0 with slope
#     beta = -(1 - exp(-lambda T)) / T.
# ---------------------------------------------------------------------------


def beta_regression_data(wide: pd.DataFrame, start: int, end: int) -> tuple[pd.Series, pd.Series]:
    """Initial log level and average annual log growth for every column of ``wide``."""
    log_start = np.log(wide.loc[start])
    growth = (np.log(wide.loc[end]) - log_start) / (end - start)
    return log_start, growth


def beta_convergence(wide: pd.DataFrame, start: int, end: int):
    """Fit g_i = alpha + beta ln w_i,start + e_i by OLS; returns an ``OLSResult``."""
    from src.regression import add_constant, ols

    log_start, growth = beta_regression_data(wide, start, end)
    return ols(growth, add_constant(log_start), names=["alpha", "beta"])


def convergence_speed(beta: float | np.ndarray, years: float) -> float | np.ndarray:
    """Annual convergence rate lambda = -ln(1 + beta T) / T.

    Defined for -1/T < beta; beta >= 0 gives lambda <= 0 (no convergence).
    Values beta <= -1/T would mean overshooting the steady state, and
    return ``inf``.
    """
    beta = np.asarray(beta, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(1 + beta * years > 0, -np.log1p(beta * years) / years, np.inf)
    return lam if lam.ndim else float(lam)


def beta_from_speed(speed: float, years: float) -> float:
    """Inverse of :func:`convergence_speed`: beta = -(1 - exp(-lambda T)) / T."""
    return float(-(1 - np.exp(-speed * years)) / years)


def half_life(speed: float | np.ndarray) -> float | np.ndarray:
    """Years needed to close half of the gap: ln 2 / lambda (inf if lambda <= 0)."""
    speed = np.asarray(speed, dtype=float)
    with np.errstate(divide="ignore"):
        result = np.where(speed > 0, np.log(2) / speed, np.inf)
    return result if result.ndim else float(result)
