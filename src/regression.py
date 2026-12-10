"""Ordinary least squares (OLS), implemented from the normal equations.

Model:  y = X b + e,  with X an (n x k) matrix whose first column is ones.

Estimation
    b_hat = argmin_b ||y - X b||^2  solves the normal equations
    (X'X) b_hat = X'y.  It is computed with ``np.linalg.solve`` rather than
    by inverting X'X explicitly, which is faster and numerically more stable.

Inference (classical assumptions: E[e|X] = 0, Var(e|X) = s^2 I, normal e)
    s^2       = e'e / (n - k)                 unbiased error variance
    Var(b_hat) = s^2 (X'X)^{-1}
    t_j       = b_j / se_j  ~  t(n - k)

Heteroskedasticity-robust (White / HC1) covariance, valid without the
constant-variance assumption:
    Var_HC1(b_hat) = n / (n - k) * (X'X)^{-1} X' diag(e_i^2) X (X'X)^{-1}
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class OLSResult:
    """Estimates and statistics of an OLS fit."""

    names: list[str]
    coef: np.ndarray
    cov: np.ndarray
    cov_robust: np.ndarray
    residuals: np.ndarray
    fitted: np.ndarray
    X: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False)

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def k(self) -> int:
        return self.X.shape[1]

    @property
    def df_resid(self) -> int:
        return self.n - self.k

    @property
    def r_squared(self) -> float:
        """Share of the variance of y explained: 1 - SSR / SST."""
        ssr = np.sum(self.residuals**2)
        sst = np.sum((self.y - self.y.mean()) ** 2)
        return float(1 - ssr / sst)

    @property
    def adj_r_squared(self) -> float:
        """R^2 penalised for the number of regressors."""
        return float(1 - (1 - self.r_squared) * (self.n - 1) / self.df_resid)

    def se(self, robust: bool = False) -> np.ndarray:
        cov = self.cov_robust if robust else self.cov
        return np.sqrt(np.diag(cov))

    def t_values(self, robust: bool = False) -> np.ndarray:
        return self.coef / self.se(robust)

    def p_values(self, robust: bool = False, alternative: str = "two-sided") -> np.ndarray:
        """p-values for H0: b_j = 0.

        ``alternative`` is "two-sided", "less" (H1: b_j < 0) or "greater".
        """
        t = self.t_values(robust)
        dist = stats.t(self.df_resid)
        if alternative == "two-sided":
            return 2 * dist.sf(np.abs(t))
        if alternative == "less":
            return dist.cdf(t)
        if alternative == "greater":
            return dist.sf(t)
        raise ValueError(f"unknown alternative: {alternative}")

    def conf_int(self, level: float = 0.95, robust: bool = False) -> np.ndarray:
        """Two-sided confidence intervals, shape (k, 2)."""
        q = stats.t(self.df_resid).ppf(0.5 + level / 2)
        se = self.se(robust)
        return np.column_stack([self.coef - q * se, self.coef + q * se])

    def summary(self, robust: bool = False) -> pd.DataFrame:
        """Coefficient table, in the style of statistical packages."""
        ci = self.conf_int(robust=robust)
        return pd.DataFrame(
            {
                "coef": self.coef,
                "std err": self.se(robust),
                "t": self.t_values(robust),
                "p (two-sided)": self.p_values(robust),
                "ci 2.5%": ci[:, 0],
                "ci 97.5%": ci[:, 1],
            },
            index=self.names,
        )

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        return np.asarray(X_new, dtype=float) @ self.coef


def add_constant(X: np.ndarray | pd.DataFrame | pd.Series) -> np.ndarray:
    """Prepend a column of ones (the intercept) to X."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.column_stack([np.ones(len(X)), X])


def ols(y, X, names: list[str] | None = None) -> OLSResult:
    """Fit ``y = X b + e`` by OLS. ``X`` must already contain the constant column.

    Raises ``np.linalg.LinAlgError`` if X'X is singular (perfect
    multicollinearity), in which case b is not identified.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Need more observations ({n}) than parameters ({k}).")

    xtx = X.T @ X
    coef = np.linalg.solve(xtx, X.T @ y)      # normal equations
    fitted = X @ coef
    residuals = y - fitted

    xtx_inv = np.linalg.inv(xtx)
    s2 = residuals @ residuals / (n - k)
    cov = s2 * xtx_inv

    meat = X.T @ (X * residuals[:, None] ** 2)
    cov_robust = n / (n - k) * xtx_inv @ meat @ xtx_inv

    names = names or ["const"] + [f"x{j}" for j in range(1, k)]
    return OLSResult(names, coef, cov, cov_robust, residuals, fitted, X, y)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def leverage(result: OLSResult) -> np.ndarray:
    """Diagonal of the hat matrix H = X (X'X)^{-1} X'.

    h_i measures how far observation i's regressors are from the others;
    0 <= h_i <= 1 and sum_i h_i = k.
    """
    X = result.X
    return np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)


def cooks_distance(result: OLSResult) -> np.ndarray:
    """Cook's distance D_i = e_i^2 / (k s^2) * h_i / (1 - h_i)^2.

    Measures how much all fitted values change when observation i is
    dropped; values above 4 / n are commonly inspected.
    """
    h = leverage(result)
    s2 = result.residuals @ result.residuals / result.df_resid
    return result.residuals**2 / (result.k * s2) * h / (1 - h) ** 2


def breusch_pagan(result: OLSResult) -> tuple[float, float]:
    """Breusch-Pagan test for heteroskedasticity (Koenker's studentised form).

    Regress the squared residuals on the original regressors. Under H0
    (constant error variance) LM = n R^2 of this auxiliary regression is
    asymptotically chi-squared with k - 1 degrees of freedom.

    Returns (LM statistic, p-value).
    """
    aux = ols(result.residuals**2, result.X)
    lm = result.n * aux.r_squared
    p_value = stats.chi2(result.k - 1).sf(lm)
    return float(lm), float(p_value)
