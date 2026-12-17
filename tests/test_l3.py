import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from builds import l3_logistic as m

rng = np.random.default_rng(3)
n, d = 400, 4
X = rng.normal(size=(n, d))
w_true = np.array([1.5, -2.0, 0.5, 0.0])
y = (rng.random(n) < 1 / (1 + np.exp(-(X @ w_true)))).astype(int)
L2 = 1e-2
# sklearn minimises C * sum(logloss) + 0.5 ||w||^2, which has the same minimiser as ours when C = 1 / (n * L2)
SK = LogisticRegression(C=1 / (n * L2), fit_intercept=False, tol=1e-12, max_iter=10000).fit(X, y)


def _ref_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x); e.flat[i] = eps
        g.flat[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


def test_sigmoid_stable():
    with np.errstate(over="raise"):
        out = m.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])


def test_logistic_loss_grad_and_hessian():
    w = rng.normal(size=d)
    J, g = m.logistic_loss_grad(w, X, y, L2)
    p = 1 / (1 + np.exp(-(X @ w)))
    ref_J = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + L2 / 2 * w @ w
    np.testing.assert_allclose(J, ref_J, rtol=1e-10)
    np.testing.assert_allclose(g, _ref_grad(lambda v: m.logistic_loss_grad(v, X, y, L2)[0], w), rtol=1e-6, atol=1e-9)
    H = m.logistic_hessian(w, X, y, L2)
    num_H = np.stack([_ref_grad(lambda v: m.logistic_loss_grad(v, X, y, L2)[1][j], w) for j in range(d)])
    np.testing.assert_allclose(H, num_H, rtol=1e-5, atol=1e-8)


def test_logistic_newton_matches_sklearn():
    np.testing.assert_allclose(m.logistic_newton(X, y, l2=L2, n_iter=25), SK.coef_.ravel(), rtol=1e-6, atol=1e-8)


def test_logistic_gd_matches_sklearn():
    np.testing.assert_allclose(m.logistic_gd(X, y, l2=L2, lr=0.5, n_iter=20000), SK.coef_.ravel(), atol=1e-5)


def test_softmax_regression_matches_sklearn():
    K = 3
    Xm = rng.normal(size=(300, 3))
    Wt = rng.normal(size=(3, K)) * 2
    ym = np.argmax(Xm @ Wt + rng.gumbel(size=(300, K)), axis=1)
    sk = LogisticRegression(C=1 / (300 * L2), fit_intercept=False, tol=1e-12, max_iter=10000).fit(Xm, ym)
    W = m.softmax_regression_fit(Xm, ym, K, l2=L2, lr=0.5, n_iter=5000)
    assert W.shape == (3, K)
    P = m.softmax_regression_proba(Xm, W)
    np.testing.assert_allclose(P.sum(1), 1.0)
    np.testing.assert_allclose(P, sk.predict_proba(Xm), atol=1e-5)


def test_gaussian_nb_matches_sklearn():
    K = 3
    Xg = np.concatenate([rng.normal(loc=c, scale=1 + c, size=(100, 2)) for c in range(K)])
    yg = np.repeat(np.arange(K), 100)
    params = m.gaussian_nb_fit(Xg, yg, K)
    sk = GaussianNB(var_smoothing=0.0).fit(Xg, yg)
    np.testing.assert_allclose(params["prior"], sk.class_prior_)
    np.testing.assert_allclose(params["mean"], sk.theta_, rtol=1e-12)
    np.testing.assert_allclose(params["var"], sk.var_, rtol=1e-10)
    np.testing.assert_allclose(m.gaussian_nb_proba(Xg, params), sk.predict_proba(Xg), atol=1e-10)


@pytest.fixture(scope="module")
def gda_data():
    S = np.array([[1.0, 0.6], [0.6, 2.0]])
    L = np.linalg.cholesky(S)
    X0 = rng.normal(size=(150, 2)) @ L.T + np.array([0.0, 0.0])
    X1 = rng.normal(size=(250, 2)) @ L.T + np.array([1.5, -1.0])
    return np.r_[X0, X1], np.r_[np.zeros(150, int), np.ones(250, int)]


def test_gda_matches_sklearn_lda(gda_data):
    Xg, yg = gda_data
    params = m.gda_fit(Xg, yg)
    np.testing.assert_allclose(params["phi"], 250 / 400)
    sk = LinearDiscriminantAnalysis(solver="lsqr").fit(Xg, yg)
    np.testing.assert_allclose(params["Sigma"], sk.covariance_, rtol=1e-10)
    np.testing.assert_allclose(m.gda_proba(Xg, params), sk.predict_proba(Xg)[:, 1], atol=1e-10)


def test_gda_posterior_is_logistic(gda_data):
    Xg, yg = gda_data
    params = m.gda_fit(Xg, yg)
    w, b = m.gda_to_logistic(params)
    np.testing.assert_allclose(1 / (1 + np.exp(-(Xg @ w + b))), m.gda_proba(Xg, params), atol=1e-10)
