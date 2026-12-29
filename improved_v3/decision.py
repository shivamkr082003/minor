"""The Answer-Retrieve-Abstain decision: two logistic regressions and two cutoffs, saved as a readable JSON file.

p_memory >= t_memory  -> answer from memory
p_search >= t_search  -> answer from the passages
otherwise             -> abstain
"""
import json
import numpy as np
from paths import exp6

MEMORY = ["memory confidence", "yes/no question"]
SEARCH = ["answer confidence", "answer-evidence similarity", "yes/no question", "passages are sufficient", "best reranker score", "agrees with memory",
          "abstains when allowed", "repeats answer when allowed to abstain", "confidence when allowed to abstain"]      # the nine v2 signals, same order as exp8
SC_M, SC_S = "memory self-consistency", "answer self-consistency"
ACTIONS = ("memory", "search", "abstain")

def columns(sc): return MEMORY + [SC_M] * sc, SEARCH + [SC_S] * sc

def _fit(X, y):
    from sklearn.linear_model import LogisticRegression
    X, y = np.asarray(X, float), np.asarray(y, int); mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 0, sd, 1.0)      # same as StandardScaler
    if y.all() or not y.any(): return dict(mean=mu.tolist(), std=sd.tolist(), coef=[0.] * X.shape[1], bias=6. if y.all() else -6.)      # tiny samples only
    m = LogisticRegression(max_iter=1000).fit((X - mu) / sd, y); return dict(mean=mu.tolist(), std=sd.tolist(), coef=m.coef_[0].tolist(), bias=float(m.intercept_[0]))

def _prob(m, X): return 1 / (1 + np.exp(-(((np.atleast_2d(np.asarray(X, float)) - m["mean"]) / np.asarray(m["std"])) @ np.asarray(m["coef"]) + m["bias"])))

class Decision:
    def __init__(self, d): self.d = d; self.sc = d["self_consistency"]; self.cut = tuple(d["cutoffs"])

    @classmethod
    def train(cls, A, sc, penalty=exp6.PENALTY, seed=1, **info):
        """A: arrays xm, xr, cm, cr, g with the self-consistency column last. Cutoffs are tuned on out-of-fold probabilities."""
        xm, xr = pick(A, sc); inner = np.random.default_rng(seed).permutation(A["g"].max() + 1)[A["g"]]
        pm, ps = exp6.fit(xm, A["cm"], inner, xm)[0], exp6.fit(xr, A["cr"], inner, xr)[0]; cut = [float(t) for t in exp6.tune(pm, ps, A["cm"], A["cr"], penalty)]
        c = columns(sc); d = cls(dict(self_consistency=bool(sc), penalty=penalty, search_cost=exp6.SEARCH_COST, cutoffs=cut, cases=len(A["g"]),
                                      memory=dict(signals=c[0], **_fit(xm, A["cm"])), search=dict(signals=c[1], **_fit(xr, A["cr"])), **info)); d.oof = pm, ps; return d

    def p_memory(self, X): return _prob(self.d["memory"], X)
    def p_search(self, X): return _prob(self.d["search"], X)
    def act(self, A): X = pick(A, self.sc); return exp6.act(self.p_memory(X[0]), self.p_search(X[1]), self.cut)

    def effect(self, which, x):
        """How much each signal pushed this probability up or down, in log-odds. For the explanation shown in the app."""
        m = self.d[which]; return dict(zip(m["signals"], ((np.asarray(x, float) - m["mean"]) / np.asarray(m["std"]) * np.asarray(m["coef"])).tolist()))

    def save(self, path): json.dump(self.d, open(path, "w"), indent=1)
    @classmethod
    def load(cls, path): return cls(json.load(open(path)))

def pick(A, sc):
    """Signal columns with or without self-consistency (always stored last)."""
    a, b = columns(sc); return A["xm"][:, :len(a)], A["xr"][:, :len(b)]
