"""L3 - Linear classification & GLMs, NumPy only.

Conventions: X (n, d) with NO intercept added for you; y (n,) labels.
Binary functions use y in {0, 1}. Multiclass functions use y in {0, ..., K-1}.
Run:   pytest tests/test_l3.py -x -q
"""
import numpy as np


# ---------- binary logistic regression ----------
# Objective (mean loss + L2):  J(w) = -(1/n) sum_i [y_i log p_i + (1-y_i) log(1-p_i)] + (l2/2) ||w||^2
# with p_i = sigmoid(x_i . w).

def sigmoid(z):
    """Stable sigmoid: no overflow warnings for z = +-1000."""
    raise NotImplementedError


def logistic_loss_grad(w, X, y, l2=0.0):
    """Return (J(w), grad J(w)). Use a stable form of log(sigmoid) (np.logaddexp helps)."""
    raise NotImplementedError


def logistic_hessian(w, X, y, l2=0.0):
    """Hessian of J at w: (1/n) X^T diag(p(1-p)) X + l2 I. Shape (d, d)."""
    raise NotImplementedError


def logistic_gd(X, y, l2=1e-2, lr=0.5, n_iter=20000):
    """Gradient descent on J from w = 0. Return w."""
    raise NotImplementedError


def logistic_newton(X, y, l2=1e-2, n_iter=25):
    """Newton's method (IRLS) on J from w = 0: w <- w - H^-1 g. Return w.

    Notice how few iterations it needs compared with GD.
    """
    raise NotImplementedError


# ---------- softmax (multinomial) regression ----------
# J(W) = mean softmax cross-entropy of logits X W  +  (l2/2) ||W||_F^2,  W shaped (d, K).

def softmax_regression_fit(X, y, K, l2=1e-2, lr=0.5, n_iter=5000):
    """Gradient descent on J(W) from W = 0. Return W (d, K).

    Reuse your M2 softmax_ce_loss_and_grad idea: dLogits = (softmax(XW) - onehot(y)) / n.
    """
    raise NotImplementedError


def softmax_regression_proba(X, W):
    """Class probabilities (n, K) for weights W."""
    raise NotImplementedError


# ---------- generative classifiers ----------

def gaussian_nb_fit(X, y, K):
    """Gaussian naive Bayes, maximum likelihood.

    Return a dict with:
      'prior': (K,) class frequencies
      'mean':  (K, d) per-class feature means
      'var':   (K, d) per-class feature variances (ddof=0, i.e. MLE)
    """
    raise NotImplementedError


def gaussian_nb_proba(X, params):
    """Posterior P(class | x), shape (n, K). Work in log space; normalise with log-sum-exp."""
    raise NotImplementedError


def gda_fit(X, y):
    """Gaussian discriminant analysis with ONE shared covariance (binary y in {0,1}), MLE.

    Return a dict with:
      'phi': P(y = 1)
      'mu0', 'mu1': (d,) class means
      'Sigma': (d, d) shared covariance = (1/n) sum_i (x_i - mu_{y_i})(x_i - mu_{y_i})^T
    """
    raise NotImplementedError


def gda_proba(X, params):
    """P(y = 1 | x) under the GDA model, shape (n,), computed from the Gaussian densities via Bayes."""
    raise NotImplementedError


def gda_to_logistic(params):
    """Exit check in code: the GDA posterior is exactly sigmoid(x . w + b).

    Derive w and b from phi, mu0, mu1, Sigma on paper, then return (w, b) such that
    sigmoid(X @ w + b) == gda_proba(X, params).
    """
    raise NotImplementedError
