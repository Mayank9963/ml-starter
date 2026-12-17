# Progress

Tick a box only when it is really true. A node is done when tests, experiments and exit checks are all ticked.

## T1: Python & NumPy fluency
Warm-up (optional but recommended): numpy-100 (rougier) one- and two-star exercises.

- [ ] Tests green: `pytest tests/test_t1.py`
- Experiments (`experiments/t1_*.py`):
  - [ ] Show exactly where naive `np.log(np.sum(np.exp(x)))` overflows (find the smallest x that gives inf) and that yours doesn't.
  - [ ] Time `pairwise_sq_dists` vs `pairwise_sq_dists_fast` for n = m = 2000, d = 100; print the peak memory of the (n, m, d) array.
- Exit checks (blank page):
  - [ ] Explain why `a[:, None, :] - b[None, :, :]` works and what it costs in memory.
  - [ ] Predict shape, strides and copy-vs-view for five indexing expressions, then check in Python.
  - [ ] Write log-sum-exp from memory and say why subtracting the max is exact, not an approximation.
- [ ] One page of notes from memory, compared with the notes PDF

## M2: Matrix calculus & the gradient checker
- [ ] Tests green: `pytest tests/test_m2.py`
- Experiments:
  - [ ] Plot rel_error of your numerical gradient against eps from 1e-1 down to 1e-12 (log-log). Explain the U shape: truncation error vs round-off.
- Exit checks:
  - [ ] Softmax + cross-entropy gradient with respect to the logits (= p - y) in three lines.
  - [ ] Jacobians of y = sigma(Wx + b) with respect to W, x and b, with shapes.
  - [ ] Why training uses reverse-mode autodiff, and what it costs in memory.
- [ ] One page of notes from memory, compared with the notes PDF

## L2: Linear regression & regularisation
- [ ] Tests green: `pytest tests/test_l2.py`
- Experiments:
  - [ ] Regularisation paths: plot ridge and lasso coefficients against lambda (log scale) on a real dataset (sklearn's diabetes data is fine). Note when each lasso coefficient hits exactly 0.
  - [ ] GD vs SGD: loss against iteration for both; then try lr values that diverge and explain why (largest eigenvalue of X^T X / n).
- Exit checks:
  - [ ] Derive the ridge solution and its SVD shrinkage factor d^2 / (d^2 + lambda).
  - [ ] Why the lasso gives exact zeros and ridge does not (geometry and subgradients).
  - [ ] OLS is the MLE under Gaussian noise; ridge is the MAP estimate under a Gaussian prior.
- [ ] One page of notes from memory, compared with the notes PDF

## L3: Linear classification & GLMs
- [ ] Tests green: `pytest tests/test_l3.py`
- Experiments:
  - [ ] Plot the decision boundaries of logistic regression, Gaussian NB and GDA on one 2-D synthetic dataset.
  - [ ] Iterations to converge (gradient norm < 1e-8): GD vs Newton. Print both counts.
  - [ ] Reliability (calibration) curve for logistic regression and Gaussian NB on held-out data.
  - [ ] Unregularised logistic regression (l2 = 0) on linearly separable data: plot ||w|| against iteration and explain.
- Exit checks:
  - [ ] Derive the gradient and Hessian of the logistic loss and prove convexity.
  - [ ] Show that shared-covariance GDA gives a logistic posterior (you coded it in `gda_to_logistic`; now do it on paper).
  - [ ] Why unregularised logistic regression diverges on separable data.
- [ ] One page of notes from memory, compared with the notes PDF
