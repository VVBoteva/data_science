"""Tests for src.indicators."""

import numpy as np
import pandas as pd
import pytest

from src import indicators as ind


def test_rebase_keeps_growth_rates():
    index = pd.Series([90.0, 99.0, 108.9])
    rebased = ind.rebase(index, 99.0)
    assert rebased.iloc[1] == pytest.approx(100)
    np.testing.assert_allclose(ind.growth_rates(rebased), ind.growth_rates(index))


def test_compound_growth_reproduces_end_value():
    rate = ind.average_annual_growth(100, 200, 10)
    assert 100 * (1 + rate) ** 10 == pytest.approx(200)


def test_arithmetic_mean_overstates_compound_growth():
    # +50 % then -50 %: arithmetic mean 0 %, but the value fell by 25 %.
    series = pd.Series([100.0, 150.0, 75.0])
    arithmetic = ind.growth_rates(series).mean()
    geometric = ind.average_annual_growth(100, 75, 2)
    assert arithmetic == pytest.approx(0)
    assert geometric < arithmetic


def test_log_growth_is_additive():
    total = ind.log_growth(100, 150) + ind.log_growth(150, 120)
    assert total == pytest.approx(ind.log_growth(100, 120))


def test_fisher_relation_and_its_approximation_error():
    g, pi = 0.15, 0.13
    exact = ind.real_growth_exact(g, pi)
    assert (1 + exact) * (1 + pi) == pytest.approx(1 + g)
    error = ind.real_growth_approx(g, pi) - exact
    assert error == pytest.approx(pi * (pi - g) / (1 + pi) * -1)


def test_real_value_and_pps():
    assert ind.real_value(pd.Series([110.0]), pd.Series([110.0])).item() == pytest.approx(100)
    # A 10,000 EUR wage in a country 50 % cheaper than the EU average
    # buys as much as 20,000 EUR at EU-average prices.
    assert ind.purchasing_power_wage(pd.Series([10_000.0]), pd.Series([50.0])).item() == 20_000


def test_add_derived_variables():
    panel = pd.DataFrame(
        {
            "iso3": ["BGR"] * 3,
            "year": [2014, 2015, 2016],
            "salary_nac": [100.0, 110.0, 121.0],
            "salary_eur": [100.0, 110.0, 121.0],
            "hicp": [50.0, 50.0, 55.0],  # deliberately not 100 in 2015
            "price_level": [50.0, 50.0, 55.0],
        }
    )
    out = ind.add_derived_variables(panel)
    np.testing.assert_allclose(out["real_wage"], [100, 110, 110])
    np.testing.assert_allclose(out["real_wage_idx"], [100, 110, 110])
    np.testing.assert_allclose(out["inflation"].iloc[1:], [0, 10])
    np.testing.assert_allclose(out["wage_pps"], [200, 220, 220])
