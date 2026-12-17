"""L2 - Linear regression & regularisation, NumPy only.

Conventions for every function here:
  X: (n, d) design matrix. NO intercept is added for you: if you want one, the caller
     adds a column of ones. Nothing here standardises X.
  y: (n,) targets. Return weights w: (d,).
Run:   pytest tests/test_l2.py -x -q
"""
import numpy as np


# ---------- ordinary least squares: minimise ||y - X w||^2 ----------

def ols_normal(X, y):
    """Solve the normal equations X^T X w = X^T y (np.linalg.solve, not inv)."""
    raise NotImplementedError


def ols_qr(X, y):
    """Least squares via the thin QR decomposition X = Q R (np.linalg.qr), then solve R w = Q^T y."""
    raise NotImplementedError


def ols_svd(X, y):
    """Least squares via the SVD X = U S V^T: w = V S^-1 U^T y (use full_matrices=False)."""
    raise NotImplementedError


def ols_gd(X, y, lr=0.1, n_iter=5000):
    """Batch gradient descent on the mean squared error L(w) = (1/n) ||y - X w||^2.

    Start at w = 0. Gradient: derive it. A Python loop over iterations is allowed.
    """
    raise NotImplementedError


def ols_sgd(X, y, lr=0.01, epochs=200, batch_size=32, seed=0):
    """Mini-batch SGD on the same mean squared error.

    Each epoch: shuffle the row order with np.random.default_rng(seed) (create the rng once),
    then step through mini-batches. Start at w = 0. Loops over epochs and batches are allowed.
    """
    raise NotImplementedError


# ---------- ridge: minimise ||y - X w||^2 + lam * ||w||^2 ----------

def ridge_closed(X, y, lam):
    """Closed form w = (X^T X + lam I)^-1 X^T y (again: solve, don't invert)."""
    raise NotImplementedError


def ridge_svd(X, y, lam):
    """Same solution through the SVD: w = V diag(s / (s^2 + lam)) U^T y.

    Exit check: derive the shrinkage factor s^2 / (s^2 + lam) on each singular direction.
    """
    raise NotImplementedError


# ---------- lasso: minimise (1/(2n)) ||y - X w||^2 + lam * ||w||_1 ----------
# (This scaling matches scikit-learn's Lasso, so the tests can compare directly.)

def soft_threshold(z, t):
    """Elementwise sign(z) * max(|z| - t, 0)."""
    raise NotImplementedError


def lasso_cd(X, y, lam, n_iter=10000, tol=1e-12):
    """Cyclic coordinate descent for the lasso objective above. Start at w = 0.

    For coordinate j, with the partial residual r_j = y - X w + X[:, j] w_j:
        w_j <- soft_threshold(X[:, j] @ r_j / n, lam) / (X[:, j] @ X[:, j] / n)
    Keep a running residual instead of recomputing X @ w each time (that is the speed trick).
    Stop when the largest change in any w_j during a full sweep is below tol.
    Loops over sweeps and coordinates are allowed.
    """
    raise NotImplementedError
