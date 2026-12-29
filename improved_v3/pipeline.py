"""The Smart-RAG steps, shared by the experiments and the live app, so both run exactly the same method.

two_round   hybrid search, reranking, a follow-up query written by the model, a second search, four passages
memory      the model's own answer and its signals
read        the answer from the passages and its signals
`run(key, payload, fn)` decides whether a model call is cached (experiments) or simply executed (app).
"""
import numpy as np
from paths import exp, exp3, exp6
import consistency

live = lambda key, payload, fn: fn()

def context(corpus, ids): return "\n\n".join(f"[{i+1}] {corpus[j]}" for i, j in enumerate(ids))

def two_round(lm, R, ce, Q, ban=None, bs=16, run=live, key=""):
    """Q: question strings. ban: per question, passage ids that may not be used (evidence-removed condition)."""
    corpus, ban = R.corpus, ban or [set()] * len(Q); x = max(map(len, ban), default=0); best = exp3.best
    cut = lambda H, k: [[i for i in h if i not in b][:k] for h, b in zip(H, ban)]; sc = lambda q, H: exp3.score(ce, [[(a, i, corpus[i]) for i in p] for a, p in zip(q, H)])
    top = lambda q, k: cut(R.top([dict(question=a) for a in q], k=k + x, hybrid=True), k)
    s1 = sc(Q, top(Q, 20)); p = [exp3.followup_prompt(lm, q, corpus[best(s, 1)[0]]) for q, s in zip(Q, s1)]
    fq = [r["answer"].split("\n")[0].strip() or q for q, r in zip(Q, run(key + "followup", [32, p], lambda: lm.generate(p, 1.0, bs, 32)))]
    s2 = sc(fq, top(fq, 10)); H = [exp3.uniq([v for z in zip(best(a, 8), best(b, 8)) for v in z] + best(a, 8) + best(b, 8))[:4] for a, b in zip(s1, s2)]
    assert all(not set(h) & b for h, b in zip(H, ban)), "removed evidence was used"
    return [dict(hits=h, followup=f, ce=max([*a.values(), *b.values()]), scores={i: max(a.get(i, -99.), b.get(i, -99.)) for i in h}) for h, f, a, b in zip(H, fq, s1, s2)]

def memory(lm, Q, sc=True, bs=16, run=live, key=""):
    p = [lm.prompt(q) for q in Q]; a = run(key + "memory", [24, p], lambda: lm.generate(p, 1.0, bs)); S = run(key + "memory_samples", [consistency.K, consistency.TEMP, p], lambda: consistency.sample(lm, p, bs)) if sc else [None] * len(Q)
    out = []
    for q, r, s in zip(Q, a, S):
        x = [exp6.logit(r["conf"]), float(exp.is_yesno(q))]; out.append(dict(answer=r["answer"], conf=r["conf"], samples=s, x=x + ([consistency.agreement(r["answer"], s)] if sc else [])))
    return out

def read(lm, R, Q, found, mem, sc=True, bs=16, run=live, key=""):
    C = [context(R.corpus, f["hits"]) for f in found]; p = [lm.prompt(q, c) for q, c in zip(Q, C)]; t = [exp6.abstain_prompt(lm, q, c) for q, c in zip(Q, C)]; j = [exp6.judge_prompt(lm, q, c) for q, c in zip(Q, C)]
    a = run(key + "answer", [24, p], lambda: lm.generate(p, 1.0, bs)); told = run(key + "told", [24, t], lambda: lm.generate(t, 1.0, bs)); judge = run(key + "judge", [1, j], lambda: lm.yesno(j, bs))
    S = run(key + "samples", [consistency.K, consistency.TEMP, p], lambda: consistency.sample(lm, p, bs)) if sc else [None] * len(Q); sup = R.support([r["answer"] for r in a], [f["hits"] for f in found]); out = []
    for q, f, m, r, w, y, s, u in zip(Q, found, mem, a, told, judge, S, sup):
        no = exp.normalize(exp6.NOINFO) in exp.normalize(w["answer"]); L = exp6.logit
        x = [L(r["conf"]), u, float(exp.is_yesno(q)), L(y), f["ce"], exp6.same(m["answer"], r["answer"]), float(no), 0.0 if no else exp6.same(w["answer"], r["answer"]), L(w["conf"])]
        out.append(dict(answer=r["answer"], conf=r["conf"], support=u, judge=y, told=w["answer"], quits=no, samples=s, x=x + ([consistency.agreement(r["answer"], s)] if sc else [])))
    return out
