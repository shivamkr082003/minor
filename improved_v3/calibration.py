"""Confidence calibration: ECE, reliability bins, and three ways to repair a confidence score.

Every calibrator is fitted on calibration questions and measured on test questions.
"""
import numpy as np
from paths import exp

def bins(conf, right, n=10):
    """Equal-width bins. One dict per non-empty bin: mean confidence, share right, count."""
    c, y = np.asarray(conf, float), np.asarray(right, float); b = np.clip((c * n).astype(int), 0, n - 1)
    return [dict(lo=i / n, hi=(i + 1) / n, conf=float(c[b == i].mean()), acc=float(y[b == i].mean()), n=int((b == i).sum())) for i in range(n) if (b == i).any()]

def ece(conf, right, n=10):
    """Expected Calibration Error: average gap between confidence and accuracy, weighted by bin size."""
    B = bins(conf, right, n); N = sum(b["n"] for b in B)
    return float(sum(b["n"] * abs(b["conf"] - b["acc"]) for b in B) / N) if N else float("nan")

def brier(conf, right): return float(np.mean((np.asarray(conf, float) - np.asarray(right, float)) ** 2))

def ece_ci(conf, right, group=None, n=10, B=1000, seed=0):
    """95% bootstrap interval. Rows of the same question are resampled together."""
    c, y = np.asarray(conf, float), np.asarray(right, float); g = np.arange(len(c)) if group is None else np.unique(np.asarray(group), return_inverse=True)[1]
    rows = [np.flatnonzero(g == i) for i in range(g.max() + 1)]; r = np.random.default_rng(seed); v = []
    for _ in range(B): i = np.concatenate([rows[j] for j in r.integers(0, len(rows), len(rows))]); v.append(ece(c[i], y[i], n))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

_z = lambda c: np.log(np.clip(c, 1e-4, 1 - 1e-4) / (1 - np.clip(c, 1e-4, 1 - 1e-4)))
_s = lambda z: 1 / (1 + np.exp(-z))

class Temperature:
    """One number. p = sigmoid(logit(confidence) / T). Keeps the ranking, cannot move the 0.5 point."""
    def fit(self, c, y):
        z, y = _z(np.asarray(c, float)), np.asarray(y, float); T = np.exp(np.linspace(np.log(.05), np.log(100), 600))
        nll = [-(y * np.log(np.clip(_s(z / t), 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - _s(z / t), 1e-9, 1))).mean() for t in T]; self.T = float(T[int(np.argmin(nll))]); return self
    def __call__(self, c): return _s(_z(np.asarray(c, float)) / self.T)

class Platt:
    """Two numbers. p = sigmoid(a * logit(confidence) + b). Keeps the ranking when a > 0."""
    def fit(self, c, y):
        X, y, w = np.c_[_z(np.asarray(c, float)), np.ones(len(c))], np.asarray(y, float), np.zeros(2)
        for _ in range(50):                                                 # Newton's method, with a tiny ridge so it always has a solution
            p = _s(X @ w); w = w - np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2), X.T @ (p - y) + 1e-6 * w)
        self.a, self.b = float(w[0]), float(w[1]); return self
    def __call__(self, c): return _s(self.a * _z(np.asarray(c, float)) + self.b)

class Isotonic:
    """A step function that never decreases. Flexible, needs more data."""
    def fit(self, c, y):
        from sklearn.isotonic import IsotonicRegression
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(np.asarray(c, float), np.asarray(y, float)); return self
    def __call__(self, c): return self.m.predict(np.asarray(c, float))

METHODS = {"temperature scaling": Temperature, "Platt scaling": Platt, "isotonic regression": Isotonic}

def summary(conf, right, group=None):
    return dict(n=len(conf), mean_conf=float(np.mean(conf)), accuracy=float(np.mean(right)), ece=ece(conf, right), ece_ci=ece_ci(conf, right, group),
                brier=brier(conf, right), auroc=exp.auroc(conf, right), bins=bins(conf, right))

def compare(cal_conf, cal_right, test_conf, test_right, group=None):
    """Raw confidence and every repaired version, all measured on the test questions."""
    out = {"raw": summary(test_conf, test_right, group)}
    if 0 < np.sum(cal_right) < len(cal_right):
        for k, M in METHODS.items(): out[k] = summary(M().fit(cal_conf, cal_right)(test_conf), test_right, group)
    return out
