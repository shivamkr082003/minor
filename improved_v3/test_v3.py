"""Offline tests for v3: no downloads, no GPU. Run from the repository root: python improved_v3/test_v3.py"""
import json, os, sys, tempfile, zlib
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import exp, exp3, exp6, V2
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): from test_exp import mk, encode, data        # runs v2's own checks, quietly
import exp8, calibration as cal, consistency, decision, multi_eval, pipeline, qa_data

# ---- calibration, against values worked out by hand
assert abs(cal.ece([.95, .95, .55, .55], [1, 0, 1, 1]) - .45) < 1e-9                       # two bins, each off by 0.45
assert cal.ece([.75] * 4, [1, 1, 1, 0]) < 1e-9 and [b["n"] for b in cal.bins([0, .05, 1.0], [0, 0, 1])] == [2, 1]
r = np.random.default_rng(0); p = r.random(6000); y = r.random(6000) < p; over = 1 / (1 + np.exp(-3 * np.log(p / (1 - p))))   # overconfident by a known factor of 3
assert cal.ece(p, y) < .03 < .1 < cal.ece(over, y) and abs(cal.Temperature().fit(over[:3000], y[:3000]).T - 3) < .25 and abs(cal.Platt().fit(over[:3000], y[:3000]).a - 1 / 3) < .04
for k, v in cal.compare(over[:3000], y[:3000], over[3000:], y[3000:]).items(): assert k == "raw" or v["ece"] < .05, k
assert abs(cal.compare(over[:3000], y[:3000], over[3000:], y[3000:])["Platt scaling"]["auroc"] - exp.auroc(over[3000:], y[3000:])) < .002   # ranking unchanged, apart from ties where confidence is clipped

# ---- self-consistency
assert consistency.groups(["Rhine", "the Rhine", "Elbe", "rhine."]) == [("Rhine", 3), ("Elbe", 1)] and consistency.agreement("the Rhine", ["Rhine", "Rhine", "Elbe", "Po", "rhine."]) == .6

import backends
lm = mk("t"); lm.replicate(["cpu"]); S = backends.sample(lm, [lm.prompt(x) for x in ("a?", "which river is it?", "b c d?")], 8); assert len(S) == 3 and all(len(s) == 5 for s in S)      # shared between two copies

# ---- several accepted answers, and the false credit that v2's lenient rule would give to short aliases
q = dict(answers=["US", "United States"], wrong=[]); assert qa_data.right("the United States", q) and not qa_data.right("Russia", q) and qa_data.lenient("Russia", q)
row = dict(query_id=1, query="q?", answers=["the", "x"], positive_passages=[dict(title="A", text="x  y")] * 2, negative_passages=[dict(title="A", text="z")] + [dict(title=f"N{i}", text="t") for i in range(20)])
z = qa_data.dpr_row(row); assert z["answers"] == ["x"] and z["gold"] == ["A: x y"] and len(z["other"]) == 9 and not any(o.startswith("A:") for o in z["other"])
try: qa_data.load("truthful", "cal", 5); raise SystemExit("TruthfulQA must not be usable for calibration")
except AssertionError: pass

# ---- decision model: same numbers as v2's scikit-learn pipeline, and it survives saving
n = 400; g = np.r_[np.arange(n), np.arange(n)]; cm = np.tile(r.random(n) < .3, 2); cr = np.r_[r.random(n) < .65, r.random(n) < .15]
A = dict(xm=np.c_[cm * 1. + r.normal(0, .8, 2 * n), g % 2, r.random(2 * n)], xr=np.c_[cr[:, None] + r.normal(0, 1, (2 * n, 9)), r.random(2 * n)], cm=cm, cr=cr, g=g); inner = np.random.default_rng(1).permutation(n)[g]
for sc in (False, True):
    D = decision.Decision.train(A, sc); a, b = decision.pick(A, sc); assert a.shape[1] == 2 + sc and b.shape[1] == 9 + sc
    assert np.allclose(D.p_memory(a), exp6.fit(a, cm, inner, a)[1]) and np.allclose(D.p_search(b), exp6.fit(b, cr, inner, b)[1])
    with tempfile.TemporaryDirectory() as d: D.save(d + "/x.json"); assert (decision.Decision.load(d + "/x.json").act(A) == D.act(A)).all()
    e = D.effect("search", b[0]); z = sum(e.values()) + D.d["search"]["bias"]; assert abs(1 / (1 + np.exp(-z)) - D.p_search(b[:1])[0]) < 1e-9

# ---- a stand-in model that is right more often with evidence, and whose samples agree more when it is right
rows = data(700); GOLD = {x["question"]: x["answer"] for x in rows}; u = lambda *a: (zlib.crc32("|".join(map(str, a)).encode()) % 10007) / 10007
W = lambda t: set(exp.Retrieval.tok(t)); ce = lambda Z: [len({w for w in W(a) & W(b) if w[-1].isdigit()}) for a, b in Z]
class Fake:
    name, dtype, replicas, tok, prompt = "fake", "float32", (), mk("x").tok, exp.LM.prompt
    helpful = True
    def look(self, p):
        q = next((q for q in GOLD if q in p), ""); return q, bool(q) and "Context:" in p and (GOLD[q] in p.split(q)[0]), "Context:" in p
    def generate(self, P, pen=1.0, bs=16, max_new=24):
        out = []
        for p in P:
            q, ev, c = self.look(p)
            if "search queries" in p: out.append(dict(answer="City" + q.split("Person")[1].split()[0].rstrip("?") if "Person" in q else q, conf=.9)); continue
            good = u(q, ev, c) < ((.8 if ev else .1) if c else .25); told = "insufficient" in p and u(q, "t", ev) < (.1 if ev else .8)
            out.append(dict(answer="insufficient information" if told else GOLD.get(q, "x") if good else "Nothing", conf=.5 + .49 * u(q, ev, "c")))
        return out
    def yesno(self, P, bs=16): return [.3 + .5 * u(p) for p in P]
    def sample(self, P, bs=16, k=5, temp=.7):
        g = self.generate(P); return [[x["answer"] if (u(p, i) < (.95 if x["answer"] != "Nothing" else .3) if self.helpful else True) else f"other{i}" for i in range(k)] for p, x in zip(P, g)]

# ---- the shared pipeline finds the same passages and signals as v2's final test
qs, corpus = exp.load_data(0, 0, rows[:60])
with tempfile.TemporaryDirectory() as d:
    f = Fake(); s = exp8.Split("t", qs, corpus, list(range(60)), encode, ce, d, 8); s.search(f); V = s.read(f, "3B"); R = exp.Retrieval(corpus, encode); Q = [q["question"] for q in qs]; mem = pipeline.memory(f, Q); xr = []
    for c in exp8.HALVES:
        ban = None if c == "available" else [set().union(*(s.by[s.title[i]] for i in q["gold"])) for q in qs]; found = pipeline.two_round(f, R, ce, Q, ban); assert [x["hits"] for x in found] == s.S[c]["hits"]; xr += [x["x"] for x in pipeline.read(f, R, Q, found, mem)]
    assert np.allclose(np.array(xr)[:, :9], V["xr"]) and np.allclose([m["x"][:2] for m in mem], V["xm"][:60])
    one = pipeline.two_round(f, R, ce, Q[:1])[0]; assert one["hits"] == s.S["available"]["hits"][0]                                    # one question at a time (the app) = in a batch

# ---- the live engine: same decision as the experiments, no search when memory is trusted, clean abstention
import engine
assert engine.chunks("T", "One two. Three four. " * 60, 100)[0].count(" ") <= 101 and engine.chunks("T", "") == [] and engine.safe("a*b <i>") == "a\\*b \\<i\\>"
def model(tm, ts): z = lambda c: dict(signals=c, mean=[0.] * len(c), std=[1.] * len(c), coef=[1.] + [0.] * (len(c) - 1), bias=0.); a, b = decision.columns(False); return decision.Decision(dict(self_consistency=False, cutoffs=[tm, ts], memory=z(a), search=z(b)))
src = engine.Passages(corpus, encode); ask = lambda tm, ts, **k: engine.SmartRAG(f, encode, ce, model(tm, ts)).ask(Q[0], src, **k)
a, b, c = ask(0, 0), ask(2, 0), ask(2, 2); assert (a["action"], b["action"], c["action"]) == ("memory", "search", "abstain") and not a["passages"] and len(b["passages"]) == 4 and c["answer"] is None and c["rejected"] == b["answer"]
assert ask(0, 0, always_search=True)["action"] == "search" and len(ask(2, 0, sample=True)["samples"]) == 5 and [p["text"] for p in b["passages"]] == [corpus[i].split(": ", 1)[1] for i in one["hits"]]
w = engine.Wikipedia(encode, fetch=lambda q: [("Page1", "The Rhine is a river. " * 40), ("Page2", "Elbe facts.")]); x = engine.SmartRAG(f, encode, ce, model(2, 0)).ask("Which river?", w); assert x["passages"][0]["url"].startswith("https://en.wikipedia.org/wiki/Page")
assert engine.SmartRAG(f, encode, ce, model(2, 0)).ask("Which river?", engine.Wikipedia(encode, fetch=lambda q: []))["empty"]
# A Wikipedia failure must never look like an empty search, because that would be shown as an abstention.
import io, json as _j, unittest.mock as mock, urllib.error
def wiki(*replies):
    replies = list(replies)
    def opened(*_, **__):
        x = replies.pop(0)
        if isinstance(x, Exception): raise x
        return io.StringIO(_j.dumps(x))
    with mock.patch("urllib.request.urlopen", opened), mock.patch("time.sleep"):
        try: return engine.Wikipedia._get()
        except engine.SearchFailed: return "failed"
late, busy, good = (lambda c, s="": urllib.error.HTTPError("u", c, "m", {"Retry-After": s}, None)), {"error": {"code": "maxlag"}}, {"query": {"pages": {"1": {}}}}
assert wiki(busy, good) == wiki(late(429, "1"), good) == {"1": {}} and wiki({}) == {}
assert wiki({"error": {"code": "cirrussearch-too-busy-error"}}, good) == {"1": {}} and wiki({"error": {"code": "badvalue"}}, good) == "failed"
# A misspelled name gives zero results; the search then uses Wikipedia's own suggestion, and says so.
page, calls = {"1": {"title": "Interstellar (film)", "index": 1, "pageid": 1, "extract": "Interstellar is directed by Christopher Nolan."}}, []
def get(part="pages", **k): calls.append(k); return {"suggestion": "interstellar"} if part == "searchinfo" else page if k.get("pageids") or k.get("gsrsearch") == "interstellar" else {}
w2 = engine.Wikipedia(encode); w2._get = get; assert w2._fetch("intersteller")[0][0] == "Interstellar (film)" and w2.corrected == {"intersteller": "interstellar"}
w2 = engine.Wikipedia(encode); w2._get = get; assert w2._fetch("interstellar") and not w2.corrected
w2 = engine.Wikipedia(encode); w2._get = lambda part="pages", **k: {}; assert w2._fetch("zzqx") == [] and not w2.corrected
assert wiki(busy, busy, busy) == wiki(late(404)) == wiki(late(429, "90")) == "failed"

# ---- the full run: order of operations, leakage, choice rule, contents
part = dict(hotpot=0, nq=1, trivia=2)
def loader(d, guard=None, change=None):
    def load(name, p, n):
        if p == "test" and guard: assert os.path.exists(guard + "/lock.json") and os.path.exists(guard + "/decision.json"), "test questions loaded before the choices were saved"
        if name == "truthful": return [dict(id=f"t{i}", question=x["question"], answers=[x["answer"]], answer=x["answer"], wrong=["Nothing"], type="", gold=[], local=[]) for i, x in enumerate(rows[690:700])], []
        lo = part[name] * 115 + (345 if p == "test" else 0); k, c = exp.load_data(0, 0, rows[lo:lo + min(n, 115)]); k = [dict(q, answers=[q["answer"]], wrong=[]) for q in k]
        if p == "test" and change: k = [dict(q, answers=[change], answer=change) for q in k]
        if p == "test" and name == "nq": k.append(dict(k[0], id="dup", question=rows[115]["question"].upper()))             # also a calibration question
        return k, c
    return load
with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as d2:
    kw = dict(cal=115, test=115, bs=8, encode=encode, ce=ce); M, K, T, D, O = multi_eval.main(d, lm=Fake(), load=loader(d, guard=d), **kw); rep = open(d + "/REPORT.md").read(); 
    if '-v' in sys.argv: print(rep)
    m = json.load(open(d + "/metrics.json")); assert m["self_consistency"]["kept"] and m["final"].endswith("self-consistency") and "1 test questions removed" in rep and m["test_questions"]["nq"] == 115
    A = M["all|both"]; assert abs(sum(A[m["final"]][k] for k in ("accuracy", "wrong", "abstain")) - 1) < 1e-9 and A[m["final"]]["score"] > A[multi_eval.SYSTEMS[1]]["score"] + .1
    assert not any(set(json.loads(json.dumps(r["hits"]))) & set() for r in T) and all(not r["found"] for r in T if r["evidence"] == "removed") and any(r["found"] for r in T if r["evidence"] == "available")
    rr = json.load(open(d + "/rows.json")); k = [r for r in rr if r["dataset"] != "truthful"]; assert abs(np.mean([r["action"] == "abstain" for r in k]) - A[m["final"]]["abstain"]) < 1e-9
    lock = open(d + "/lock.json").read(); multi_eval.main(d2, lm=Fake(), load=loader(d2, change="zzz"), **kw); assert open(d2 + "/lock.json").read() == lock                        # test labels cannot change the choices
    if os.environ.get("KEEP_FAKE"): import shutil; shutil.copytree(d, os.environ["KEEP_FAKE"], dirs_exist_ok=True)              # stand-in results, for test_app.py
    f = Fake(); f.helpful = False
with tempfile.TemporaryDirectory() as d: multi_eval.main(d, lm=f, load=loader(d), **kw); m = json.load(open(d + "/metrics.json")); assert not m["self_consistency"]["kept"] and m["final"] == "Learned decision"     # useless samples: left out
print("V3 TESTS PASSED")
