"""M2 - Matrix calculus & a gradient checker.

You will reuse numerical_grad and rel_error in every later build: get them right.
Derive each analytic gradient ON PAPER first, then code it.
Run:   pytest tests/test_m2.py -x -q
"""
import numpy as np


def numerical_grad(f, x, eps=1e-6):
    """Centred finite-difference gradient of a scalar function f at x.

    f: callable taking an array shaped like x, returning a float.
    x: float array of any shape. Do not modify x permanently.
    Returns an array shaped like x with g[i] = (f(x + eps e_i) - f(x - eps e_i)) / (2 eps).
    A Python loop over the entries of x IS allowed here (np.nditer or a flat index).
    """
    raise NotImplementedError


def rel_error(a, b):
    """max |a - b| / max(|a| + |b|, 1e-12), elementwise, returned as one float.

    Rule of thumb for float64 + centred differences: < 1e-7 is correct, > 1e-4 is a bug.
    """
    raise NotImplementedError


def grad_quadratic_form(A, x):
    """Gradient of f(x) = x^T A x with respect to x. A is square, NOT necessarily symmetric."""
    raise NotImplementedError


def grad_least_squares(A, x, b):
    """Gradient of f(x) = ||A x - b||^2 with respect to x."""
    raise NotImplementedError


def grad_logdet(X):
    """Gradient of f(X) = log det X with respect to the matrix X (X invertible, det > 0)."""
    raise NotImplementedError


def softmax_ce_loss_and_grad(Z, y):
    """Mean softmax cross-entropy over a batch, and its gradient w.r.t. the logits.

    Z: (n, K) logits. y: (n,) integer class labels in [0, K).
    loss = -(1/n) * sum_i log softmax(Z_i)[y_i]
    Returns (loss, dZ) with dZ shaped (n, K). Expected answer: (softmax(Z) - onehot(y)) / n.
    Must be numerically stable (logits around 1000 must not give nan).
    """
    raise NotImplementedError
