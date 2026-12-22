"""Offline test for the decision system: synthetic signals with known quality, then the full pipeline on a tiny model."""
import tempfile
import numpy as np
from test_exp import mk, encode, exp, data
import exp6

r = np.random.default_rng(0); n = 600; g = np.r_[np.arange(n), np.arange(n)]
cm = np.tile(r.random(n) < .25, 2); cr = np.r_[r.random(n) < .65, r.random(n) < .1]
v = lambda A: exp6.value(A, cm, cr).mean(); always = exp6.value(np.ones(2 * n, int), cm, cr).mean()
z = lambda c, s: (c * 2.0 + r.normal(0, s, len(c)))[:, None]
nm = np.tile(r.normal(0, .3, n), 2)
A, pm, pr = exp6.cross_fit((cm * 2.0 + nm)[:, None], z(cr, .3), cm, cr, g)                   # near-perfect signals
assert (A[cm] == 0).mean() > .97 and (A[~cm & ~cr] == 2).mean() > .97 and (A[~cm & cr] == 1).mean() > .97
A, *_ = exp6.cross_fit(np.tile(r.random(n), 2)[:, None], r.random(2 * n)[:, None], cm, cr, g)  # useless signals: near the best constant action
assert v(A) > max(always, -exp6.SEARCH_COST) - .04
assert (exp6.value(np.array([0, 0, 1, 1, 2]), np.array([1, 0, 0, 0, 1], bool), np.array([0, 0, 1, 0, 1], bool)) == np.array([1, -1, .95, -1.05, -.05])).all()
B, *_ = exp6.cross_fit((cm * 2.0 + nm)[:, None], z(cr, 2), cm, cr, g, pen=4); C, *_ = exp6.cross_fit((cm * 2.0 + nm)[:, None], z(cr, 2), cm, cr, g, pen=.5)
assert (B == 2).mean() > (C == 2).mean()                                                       # costlier errors, more abstaining

lm = mk("t"); s = exp6.sample(lm, [lm.prompt("a?"), lm.prompt("which river is it?")], 2); assert [len(x) for x in s] == [5, 5]
assert exp6.agree("the Rhine", ["Rhine", "Rhine", "Elbe", "Po", "rhine."]) == .6
W = lambda t: set(exp.Retrieval.tok(t)); ce = lambda P: [len(W(a) & W(b)) / len(W(b)) for a, b in P]
with tempfile.TemporaryDirectory() as d:
    kw = dict(out=d, n=40, bs=8, ds=data(40), encode=encode, make_lm=mk, ce=ce); S, D = exp6.main(**kw); S2, D2 = exp6.main(**kw)
    assert D == D2 and all((S[k][0] == S2[k][0]).all() for k in S)
    qs, corpus = exp.load_data(400, 440, data(40)); assert not any(set(q["gold"]) & set(h) for q, h in zip(qs, D["removed"]["hits"]))
    assert any(set(q["gold"]) & set(h) for q, h in zip(qs, D["available"]["hits"]))
print("DECISION TESTS PASSED")
