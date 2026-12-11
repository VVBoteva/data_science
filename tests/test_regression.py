"""Tests for src.regression: compare the from-scratch OLS with reference implementations."""

import numpy as np
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression

from src.regression import (
    add_constant,
    breusch_pagan,
    cooks_distance,
    f_test,
    leverage,
    ols,
    partial_out,
    vif,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 2))
    y = 1.5 - 2.0 * x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.3, size=50)
    return x, y


def test_exact_line_is_recovered():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    fit = ols(3 + 2 * x, add_constant(x))
    np.testing.assert_allclose(fit.coef, [3, 2])
    np.testing.assert_allclose(fit.residuals, 0, atol=1e-12)
    assert fit.r_squared == pytest.approx(1)


def test_matches_numpy_lstsq_and_sklearn(data):
    x, y = data
    fit = ols(y, add_constant(x))
    lstsq, *_ = np.linalg.lstsq(add_constant(x), y, rcond=None)
    np.testing.assert_allclose(fit.coef, lstsq)

    sk = LinearRegression().fit(x, y)
    np.testing.assert_allclose(fit.coef, [sk.intercept_, *sk.coef_])
    assert fit.r_squared == pytest.approx(sk.score(x, y))


def test_standard_errors_match_scipy_linregress(data):
    x, y = data
    fit = ols(y, add_constant(x[:, 0]))
    ref = stats.linregress(x[:, 0], y)
    assert fit.coef[1] == pytest.approx(ref.slope)
    assert fit.se()[1] == pytest.approx(ref.stderr)
    assert fit.se()[0] == pytest.approx(ref.intercept_stderr)
    assert fit.p_values()[1] == pytest.approx(ref.pvalue)


def test_residuals_are_orthogonal_to_regressors(data):
    # The normal equations say exactly X'e = 0.
    x, y = data
    fit = ols(y, add_constant(x))
    np.testing.assert_allclose(fit.X.T @ fit.residuals, 0, atol=1e-10)


def test_one_sided_p_value_is_half_of_two_sided_for_negative_coef(data):
    x, y = data
    fit = ols(y, add_constant(x))
    assert fit.coef[1] < 0
    assert fit.p_values(alternative="less")[1] == pytest.approx(fit.p_values()[1] / 2)


def test_robust_covariance_equals_classical_under_equal_residuals():
    # With |e_i| constant, HC1 reduces to the classical formula.
    X = add_constant(np.array([-1.0, -1.0, 1.0, 1.0]))
    y = np.array([1.0, -1.0, 1.0, -1.0])
    fit = ols(y, X)
    np.testing.assert_allclose(fit.cov_robust, fit.cov)


def test_collinear_regressors_raise():
    x = np.arange(5.0)
    with pytest.raises(np.linalg.LinAlgError):
        ols(x, add_constant(np.column_stack([x, 2 * x])))


# --- diagnostics -----------------------------------------------------------



def test_leverage_sums_to_number_of_parameters(data):
    x, y = data
    fit = ols(y, add_constant(x))
    h = leverage(fit)
    assert h.sum() == pytest.approx(fit.k)
    assert np.all((h > 0) & (h < 1))


def test_cooks_distance_matches_leave_one_out_definition(data):
    x, y = data
    X = add_constant(x)
    fit = ols(y, X)
    s2 = fit.residuals @ fit.residuals / fit.df_resid
    i = 7
    loo = ols(np.delete(y, i), np.delete(X, i, axis=0))
    direct = np.sum((fit.fitted - X @ loo.coef) ** 2) / (fit.k * s2)
    assert cooks_distance(fit)[i] == pytest.approx(direct)


def test_breusch_pagan_detects_heteroskedasticity():
    rng = np.random.default_rng(5)
    x = rng.uniform(1, 10, size=400)
    homo = 2 + x + rng.normal(size=400)
    hetero = 2 + x + rng.normal(size=400) * x
    assert breusch_pagan(ols(homo, add_constant(x)))[1] > 0.01
    assert breusch_pagan(ols(hetero, add_constant(x)))[1] < 0.001


def test_f_test_with_one_restriction_equals_squared_t(data):
    x, y = data
    full = ols(y, add_constant(x))
    restricted = ols(y, add_constant(x[:, 0]))
    f_stat, p_value = f_test(restricted, full)
    assert f_stat == pytest.approx(full.t_values()[2] ** 2)
    assert p_value == pytest.approx(full.p_values()[2])


def test_f_test_for_all_slopes_matches_r_squared_formula(data):
    x, y = data
    full = ols(y, add_constant(x))
    constant_only = ols(y, np.ones((len(y), 1)))
    f_stat, _ = f_test(constant_only, full)
    r2, n, k = full.r_squared, full.n, full.k
    assert f_stat == pytest.approx(r2 / (k - 1) / ((1 - r2) / (n - k)))


def test_vif_equals_diagonal_of_inverse_correlation_matrix():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(200, 3))
    z[:, 2] = z[:, 0] + 0.5 * rng.normal(size=200)
    expected = np.diag(np.linalg.inv(np.corrcoef(z, rowvar=False)))
    np.testing.assert_allclose(vif(z), expected)


def test_frisch_waugh_lovell(data):
    x, y = data
    full = ols(y, add_constant(x))
    Z = add_constant(x[:, 0])
    partial = ols(partial_out(y, Z), add_constant(partial_out(x[:, 1], Z)))
    assert partial.coef[1] == pytest.approx(full.coef[2])
    np.testing.assert_allclose(partial.residuals, full.residuals, atol=1e-12)
