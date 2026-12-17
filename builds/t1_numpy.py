"""T1 - Python & NumPy fluency.

Rules for this whole folder: NumPy only (no scipy, no sklearn, no torch).
No Python loops over data in this file unless a docstring says a loop is allowed.
Run the tests with:   pytest tests/test_t1.py -x -q
"""
import numpy as np
from numpy.lib.stride_tricks import as_strided


def logsumexp(x, axis=-1):
    """Return log(sum(exp(x))) along `axis`, without overflow or underflow.

    x: array of any shape. The result has `axis` removed (like np.sum(..., axis=axis)).
    Must give finite, correct answers for x = [1000, 1000] and x = [-1000, -1000].
    Hint: subtract the max along the axis first, then add it back. Why is that exact?
    """
    raise NotImplementedError


def softmax(x, axis=-1):
    """Stable softmax along `axis`. Same shape as x; sums to 1 along `axis`."""
    raise NotImplementedError


def log_softmax(x, axis=-1):
    """Stable log-softmax along `axis`. Same shape as x.

    Must stay finite where softmax underflows to 0 (e.g. x = [0, -2000]).
    Do NOT compute np.log(softmax(x)).
    """
    raise NotImplementedError


def pairwise_sq_dists(A, B):
    """Squared Euclidean distances between rows of A (n x d) and rows of B (m x d).

    Returns an (n x m) array D with D[i, j] = ||A[i] - B[j]||^2.
    Use broadcasting: A[:, None, :] - B[None, :, :]. (Think: what does it cost in memory?)
    """
    raise NotImplementedError


def pairwise_sq_dists_fast(A, B):
    """Same output as pairwise_sq_dists, but never build the (n, m, d) array.

    Use ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b  (np.einsum or @ for the a.b part).
    Clip tiny negative values (round-off) to 0.
    """
    raise NotImplementedError


def conv2d_valid(x, k):
    """2-D 'valid' cross-correlation (what deep-learning libraries call convolution).

    x: (H, W) image, k: (kh, kw) kernel.
    Returns (H - kh + 1, W - kw + 1) with out[i, j] = sum(x[i:i+kh, j:j+kw] * k).
    Build a (H-kh+1, W-kw+1, kh, kw) view of x with as_strided, then one np.einsum.
    No loops.
    """
    raise NotImplementedError
