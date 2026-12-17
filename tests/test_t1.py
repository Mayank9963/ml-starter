import numpy as np
import pytest
from scipy.special import logsumexp as sp_lse, softmax as sp_softmax, log_softmax as sp_log_softmax
from scipy.spatial.distance import cdist
from scipy.signal import correlate2d

from builds import t1_numpy as m

rng = np.random.default_rng(0)


def test_logsumexp_matches_scipy():
    x = rng.normal(size=(4, 7))
    for ax in (0, 1, -1):
        np.testing.assert_allclose(m.logsumexp(x, axis=ax), sp_lse(x, axis=ax), rtol=1e-12)


def test_logsumexp_extremes():
    with np.errstate(all="raise"):           # any overflow/underflow warning fails the test
        np.testing.assert_allclose(m.logsumexp(np.array([1000.0, 1000.0])), 1000 + np.log(2))
        np.testing.assert_allclose(m.logsumexp(np.array([-1000.0, -1000.0])), -1000 + np.log(2))


def test_softmax_matches_scipy_and_is_stable():
    x = rng.normal(size=(5, 3)) * 10
    np.testing.assert_allclose(m.softmax(x, axis=1), sp_softmax(x, axis=1), rtol=1e-12)
    np.testing.assert_allclose(m.softmax(x, axis=0), sp_softmax(x, axis=0), rtol=1e-12)
    big = np.array([[1000.0, 999.0, -1000.0]])
    out = m.softmax(big)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out.sum(), 1.0)


def test_log_softmax_stable():
    x = np.array([[0.0, -2000.0, 5.0]])
    out = m.log_softmax(x)
    assert np.all(np.isfinite(out)), "log_softmax must not return -inf where softmax underflows"
    np.testing.assert_allclose(out, sp_log_softmax(x, axis=-1), rtol=1e-12)


def test_pairwise_sq_dists():
    A, B = rng.normal(size=(20, 5)), rng.normal(size=(13, 5))
    ref = cdist(A, B, "sqeuclidean")
    np.testing.assert_allclose(m.pairwise_sq_dists(A, B), ref, rtol=1e-10)
    out = m.pairwise_sq_dists_fast(A, B)
    assert out.shape == (20, 13)
    np.testing.assert_allclose(out, ref, rtol=1e-8, atol=1e-10)
    assert np.all(m.pairwise_sq_dists_fast(A, A) >= 0), "clip round-off negatives to 0"


@pytest.mark.parametrize("H,W,kh,kw", [(8, 9, 3, 3), (10, 7, 2, 4), (5, 5, 5, 5)])
def test_conv2d_valid(H, W, kh, kw):
    x, k = rng.normal(size=(H, W)), rng.normal(size=(kh, kw))
    np.testing.assert_allclose(m.conv2d_valid(x, k), correlate2d(x, k, mode="valid"), rtol=1e-10, atol=1e-12)


def test_conv2d_noncontiguous_input():
    x = rng.normal(size=(12, 14))[::2, 1::2]      # a strided view, not a fresh array
    k = rng.normal(size=(2, 3))
    np.testing.assert_allclose(m.conv2d_valid(x, k), correlate2d(x, k, mode="valid"), rtol=1e-10, atol=1e-12)
