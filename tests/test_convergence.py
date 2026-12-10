"""Tests for the σ-convergence part of src.convergence."""

import numpy as np
import pandas as pd
import pytest

from src import convergence as cv


def test_sigma_is_scale_free():
    x = np.array([10.0, 20.0, 40.0])
    assert cv.sigma(x) == pytest.approx(cv.sigma(1000 * x))
    assert cv.coefficient_of_variation(x) == pytest.approx(cv.coefficient_of_variation(3 * x))


def test_sigma_of_equal_values_is_zero():
    assert cv.sigma([5.0, 5.0, 5.0]) == 0


def test_weighted_sigma_with_equal_weights_matches_unweighted():
    x = np.array([10.0, 20.0, 40.0])
    assert cv.sigma(x, weights=[2, 2, 2]) == pytest.approx(cv.sigma(x))


def test_gini_matches_definition_and_known_values():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 10, size=15)
    by_definition = np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) ** 2 * x.mean())
    assert cv.gini(x) == pytest.approx(by_definition)
    assert cv.gini([3.0, 3.0, 3.0]) == pytest.approx(0)
    # One unit owns everything: G = (n - 1) / n.
    assert cv.gini([0.0, 0.0, 0.0, 1.0]) == pytest.approx(0.75)


def test_dispersion_table_shape():
    wide = pd.DataFrame({"A": [1.0, 2.0], "B": [2.0, 2.0]}, index=[2010, 2011])
    table = cv.dispersion_table(wide)
    assert table.shape == (2, len(cv.DISPERSION_MEASURES))
    assert table.loc[2011, "Gini"] == pytest.approx(0)


def test_bootstrap_is_reproducible_and_centred():
    wide = pd.DataFrame(
        np.exp(np.random.default_rng(1).normal(size=(2, 30)) * [[1.0], [0.5]]),
        index=[2010, 2024],
    )
    a = cv.bootstrap_sigma_change(wide, 2010, 2024, n_resamples=2000, seed=7)
    b = cv.bootstrap_sigma_change(wide, 2010, 2024, n_resamples=2000, seed=7)
    np.testing.assert_array_equal(a, b)
    point = cv.sigma(wide.loc[2024]) - cv.sigma(wide.loc[2010])
    low, high = cv.percentile_interval(a)
    assert low < point < high


# --- β-convergence ---------------------------------------------------------


def test_speed_and_beta_are_inverse():
    for lam in [0.01, 0.02, 0.05]:
        assert cv.convergence_speed(cv.beta_from_speed(lam, 14), 14) == pytest.approx(lam)


def test_barro_two_percent_rule_half_life():
    # The classic 2 % per year implies a half-life of about 35 years.
    assert cv.half_life(0.02) == pytest.approx(34.66, abs=0.01)


def test_no_convergence_gives_infinite_half_life():
    assert cv.convergence_speed(0.0, 10) == pytest.approx(0)
    assert cv.half_life(cv.convergence_speed(0.01, 10)) == np.inf


def test_beta_convergence_recovers_simulated_speed():
    # Countries converge exactly at rate lambda towards a common level.
    lam, years = 0.04, 14
    log_w0 = np.linspace(9.0, 10.5, 20)
    log_star = 10.5
    log_wT = log_star + np.exp(-lam * years) * (log_w0 - log_star)
    wide = pd.DataFrame(np.exp([log_w0, log_wT]), index=[2010, 2024])
    fit = cv.beta_convergence(wide, 2010, 2024)
    assert cv.convergence_speed(fit.coef[1], years) == pytest.approx(lam)
