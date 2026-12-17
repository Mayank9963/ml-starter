import numpy as np
import pytest
from sklearn.linear_model import Ridge, Lasso

from builds import l2_linear as m

rng = np.random.default_rng(2)
n, d = 200, 6
X = rng.normal(size=(n, d))
w_true = np.array([2.0, -1.0, 0.0, 0.5, 0.0, 3.0])
y = X @ w_true + 0.3 * rng.normal(size=n)
W_REF = np.linalg.lstsq(X, y, rcond=None)[0]


@pytest.mark.parametrize("fn", ["ols_normal", "ols_qr", "ols_svd"])
def test_ols_exact(fn):
    np.testing.assert_allclose(getattr(m, fn)(X, y), W_REF, rtol=1e-9, atol=1e-10)


def test_ols_gd():
    np.testing.assert_allclose(m.ols_gd(X, y, lr=0.1, n_iter=5000), W_REF, atol=1e-6)


def test_ols_sgd_close():
    w = m.ols_sgd(X, y, lr=0.01, epochs=200, batch_size=32, seed=0)
    assert np.max(np.abs(w - W_REF)) < 0.05, "SGD should land near the OLS solution"


def test_ols_qr_beats_normal_equations_when_ill_conditioned():
    # columns nearly collinear: cond(X) ~ 1e7, so cond(X^T X) ~ 1e14
    Z = rng.normal(size=(100, 3))
    Xb = np.c_[Z, Z[:, 0] + 1e-7 * rng.normal(size=100)]
    wt = np.array([1.0, 2.0, -1.0, 0.5])
    yb = Xb @ wt
    err_qr = np.linalg.norm(m.ols_qr(Xb, yb) - wt)
    err_ne = np.linalg.norm(m.ols_normal(Xb, yb) - wt)
    assert err_qr < 1e-6
    assert err_ne > 10 * err_qr, "the normal equations should lose digits here; make sure you solve X^T X"


@pytest.mark.parametrize("lam", [0.1, 5.0, 100.0])
@pytest.mark.parametrize("fn", ["ridge_closed", "ridge_svd"])
def test_ridge_matches_sklearn(fn, lam):
    ref = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
    np.testing.assert_allclose(getattr(m, fn)(X, y, lam), ref, rtol=1e-9, atol=1e-10)


def test_soft_threshold():
    z = np.array([-3.0, -0.5, 0.0, 0.2, 2.0])
    np.testing.assert_allclose(m.soft_threshold(z, 1.0), [-2.0, 0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize("lam", [0.01, 0.1, 0.5])
def test_lasso_matches_sklearn(lam):
    ref = Lasso(alpha=lam, fit_intercept=False, tol=1e-14, max_iter=200000).fit(X, y).coef_
    np.testing.assert_allclose(m.lasso_cd(X, y, lam), ref, atol=1e-6)


def test_lasso_gives_exact_zeros():
    w = m.lasso_cd(X, y, 0.3)
    assert np.sum(w == 0.0) >= 2, "lasso should set the irrelevant weights to exactly 0"
