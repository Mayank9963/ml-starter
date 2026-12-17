import numpy as np
from scipy.special import softmax as sp_softmax

from builds import m2_gradcheck as m

rng = np.random.default_rng(1)


def _ref_grad(f, x, eps=1e-6):
    """The tests' own trusted checker, so a bug in yours can't hide a bug elsewhere."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; fp = f(x)
        x[i] = old - eps; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def test_numerical_grad_known_function():
    x = rng.normal(size=(3, 4))
    x0 = x.copy()
    g = m.numerical_grad(lambda v: np.sum(v ** 3) + np.sum(np.sin(v)), x)
    np.testing.assert_allclose(g, 3 * x0 ** 2 + np.cos(x0), rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(x, x0)        # x must be unchanged afterwards


def test_rel_error():
    assert m.rel_error(np.ones(3), np.ones(3)) == 0.0
    assert abs(m.rel_error(np.array([1.0]), np.array([1.1])) - 0.1 / 2.1) < 1e-12


def test_grad_quadratic_form_nonsymmetric():
    A, x = rng.normal(size=(5, 5)), rng.normal(size=5)
    g = m.grad_quadratic_form(A, x)
    assert m.rel_error(g, _ref_grad(lambda v: v @ A @ v, x.copy())) < 1e-7


def test_grad_least_squares():
    A, x, b = rng.normal(size=(8, 4)), rng.normal(size=4), rng.normal(size=8)
    g = m.grad_least_squares(A, x, b)
    assert m.rel_error(g, _ref_grad(lambda v: np.sum((A @ v - b) ** 2), x.copy())) < 1e-7


def test_grad_logdet():
    B = rng.normal(size=(4, 4))
    X = B @ B.T + 4 * np.eye(4) + 0.3 * rng.normal(size=(4, 4))   # invertible, not symmetric
    assert np.linalg.det(X) > 0
    g = m.grad_logdet(X)
    assert m.rel_error(g, _ref_grad(lambda M: np.log(np.linalg.det(M)), X.copy())) < 1e-6


def test_softmax_ce_loss_and_grad():
    n, K = 6, 4
    Z, y = rng.normal(size=(n, K)), rng.integers(0, K, size=n)
    loss, dZ = m.softmax_ce_loss_and_grad(Z, y)
    ref_loss = -np.mean(np.log(sp_softmax(Z, axis=1))[np.arange(n), y])
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-12)
    num = _ref_grad(lambda V: m.softmax_ce_loss_and_grad(V, y)[0], Z.copy())
    assert m.rel_error(dZ, num) < 1e-7


def test_softmax_ce_stable():
    Z = np.array([[1000.0, 0.0, -1000.0], [0.0, 1000.0, 0.0]])
    loss, dZ = m.softmax_ce_loss_and_grad(Z, np.array([2, 1]))
    assert np.isfinite(loss) and np.all(np.isfinite(dZ))
    np.testing.assert_allclose(loss, 1000.0, rtol=1e-9)   # row 1 costs 2000, row 2 costs ~0
