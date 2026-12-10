"""Index numbers, inflation and real wages.

Notation used throughout (see Section 3 of the notebook):

* ``P_t``  price index (HICP) in year t, with ``P_b = 100`` in base year b
* ``W_t``  nominal wage in year t
* ``w_t = W_t / (P_t / 100)``  real wage, in prices of the base year
* ``pi_t = P_t / P_{t-1} - 1``  inflation rate
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rebase(index: pd.Series, base_value: float) -> pd.Series:
    """Rescale an index so that the observation equal to ``base_value`` becomes 100.

    Because an index carries information only in *ratios*, multiplying it by
    a constant changes the base year without changing any growth rate.
    """
    return index / base_value * 100


def growth_rates(series: pd.Series) -> pd.Series:
    """Period-to-period growth rate ``x_t / x_{t-1} - 1`` (first value NaN)."""
    return series / series.shift(1) - 1


def cumulative_growth(series: pd.Series) -> float:
    """Total growth between the first and last observation, ``x_T / x_0 - 1``."""
    return series.iloc[-1] / series.iloc[0] - 1


def average_annual_growth(start: float, end: float, years: float) -> float:
    """Geometric average (compound annual) growth rate ``(end / start)^(1/years) - 1``.

    This is the constant rate that turns ``start`` into ``end`` in ``years``
    years. The arithmetic mean of yearly rates is always at least as large
    (AM-GM inequality), so it overstates the typical growth.
    """
    if start <= 0 or end <= 0 or years <= 0:
        raise ValueError("start, end and years must be positive")
    return (end / start) ** (1 / years) - 1


def log_growth(start: float, end: float, years: float = 1) -> float:
    """Average annual *log* growth ``ln(end / start) / years``.

    Log growth rates add up over time and approximate ordinary rates for
    small values: ``ln(1 + g) = g - g^2/2 + ...``.
    """
    return float(np.log(end / start) / years)


def real_value(nominal: pd.Series, price_index: pd.Series) -> pd.Series:
    """Deflate a nominal series: ``nominal / (price_index / 100)``.

    The result is expressed in prices of the index's base year.
    """
    return nominal / (price_index / 100)


def real_growth_exact(nominal_growth: float, inflation: float) -> float:
    """Exact real growth (Fisher relation): ``(1 + g) / (1 + pi) - 1``."""
    return (1 + nominal_growth) / (1 + inflation) - 1


def real_growth_approx(nominal_growth: float, inflation: float) -> float:
    """First-order approximation of real growth: ``g - pi``.

    The error is ``pi * (pi - g) / (1 + pi)``, small only when inflation is
    small, which is why the exact relation is used in the analysis.
    """
    return nominal_growth - inflation


def purchasing_power_wage(wage_eur: pd.Series, price_level: pd.Series) -> pd.Series:
    """Wage adjusted for price levels across countries: ``wage_eur / (PLI / 100)``.

    With the price level index relative to the EU average (EU27 = 100), the
    result is the wage in euros *at EU-average prices*: a wage that buys the
    same basket of goods counts the same in every country, like Eurostat's
    purchasing power standard (PPS).
    """
    return wage_eur / (price_level / 100)


def add_derived_variables(panel: pd.DataFrame, base_year: int = 2015) -> pd.DataFrame:
    """Add inflation, real wages and purchasing-power wages to the panel.

    New columns
    -----------
    inflation      HICP inflation rate, % per year
    real_wage      national-currency salary in ``base_year`` prices
    real_wage_idx  real wage index, 2010 = 100 (per country)
    wage_pps       salary in EUR at EU-average prices (cross-country comparable)
    """
    out = panel.sort_values(["iso3", "year"]).copy()
    by_country = out.groupby("iso3", group_keys=False)

    hicp = by_country["hicp"].transform(
        lambda s: rebase(s, s[out.loc[s.index, "year"] == base_year].iloc[0])
    )
    out["inflation"] = by_country["hicp"].transform(growth_rates) * 100
    out["real_wage"] = real_value(out["salary_nac"], hicp)
    out["real_wage_idx"] = by_country["real_wage"].transform(lambda s: rebase(s, s.iloc[0]))
    out["wage_pps"] = purchasing_power_wage(out["salary_eur"], out["price_level"])
    return out.reset_index(drop=True)
