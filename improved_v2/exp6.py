"""Smart-RAG v2, Decision: answer from memory, search, or say the information is insufficient. Dev split only.

Every question is tested twice: evidence available, and evidence removed (its gold paragraphs are taken out of the corpus).
Score per question: right +1, abstain 0, wrong -PENALTY, minus SEARCH_COST when the system searched.
"""
import argparse, json, math, os
import numpy as np
import exp, exp3
from exp3 import best, uniq, score

PENALTY, SEARCH_COST, K, TEMP = 1.0, 0.05, 5, 0.7
NOINFO = "insufficient information"

def judge_prompt(lm, q, ctx):
    return lm.tok.apply_chat_template([{"role": "system", "content": "Decide whether the context contains all the information needed to answer the question. Reply with yes or no only."},
        {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}\nEnough information:"}], tokenize=False, add_generation_prompt=True)

def abstain_prompt(lm, q, ctx):
    return lm.tok.apply_chat_template([{"role": "system", "content": "Answer the question using ONLY the context. Reply with a short phrase (a few words), no explanation. "
        f"If the context does not contain the answer, reply exactly: {NOINFO}"}, {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer:"}],
        tokenize=False, add_generation_prompt=True)

def sample(lm, prompts, bs, k=K, temp=TEMP, max_new=24):
    """k sampled answers per prompt."""
    torch, out = lm.torch, [None] * len(prompts); torch.manual_seed(0)
    with torch.no_grad():
        for idx, x in lm._batches(prompts, bs):
            g = lm.model.generate(**x, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=1.0, top_k=0, repetition_penalty=1.0,
                                  num_return_sequences=k, pad_token_id=lm.tok.pad_token_id)[:, x["input_ids"].shape[1]:]
            t = [s.strip() for s in lm.tok.batch_decode(g, skip_special_tokens=True)]
            for r, j in enumerate(idx): out[j] = t[r * k:(r + 1) * k]
    return out

same = lambda a, b: float(exp.normalize(a) == exp.normalize(b) or exp.f1(a, b) >= .5)
agree = lambda a, S: float(np.mean([same(a, s) for s in S]))
logit = lambda p: math.log(min(max(p, 1e-4), 1 - 1e-4) / (1 - min(max(p, 1e-4), 1 - 1e-4)))

# ---------------------------------------------------------------- decision rules
def act(pm, pr, t):                                    # 0 = answer from memory, 1 = search then answer, 2 = search then abstain
    return np.where(pm >= t[0], 0, np.where(pr >= t[1], 1, 2))

def value(a, cm, cr, pen=PENALTY, cost=SEARCH_COST):
    v = lambda c: np.where(c, 1.0, -pen)
    return np.where(a == 0, v(cm), np.where(a == 1, v(cr) - cost, -cost))

def tune(pm, pr, cm, cr, pen=PENALTY):
    grid = lambda p: np.r_[-np.inf, np.unique(np.quantile(p, np.linspace(.02, .98, 49))), np.inf]
    return max(((a, b) for a in grid(pm) for b in grid(pr)), key=lambda t: value(act(pm, pr, t), cm, cr, pen).mean())

def fit(X, y, g, Xt):
    """Logistic regression: out-of-fold probabilities for the training rows, and probabilities for the test rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)); oof = np.zeros(len(y))
    if y.all() or not y.any(): return np.full(len(y), float(y[0])), np.full(len(Xt), float(y[0]))
    for f in range(5):
        te = g % 5 == f; tr = ~te
        oof[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] if 0 < y[tr].sum() < tr.sum() else y[tr].mean()
    return oof, mk().fit(X, y).predict_proba(Xt)[:, 1]

def cross_fit(Xm, Xr, cm, cr, g, learned=True, pen=PENALTY, seed=0):
    """Both copies of a question stay in the same fold. Models and thresholds never see the fold they are applied to."""
    n = g.max() + 1; fold = (np.random.default_rng(seed).permutation(n) % 5)[g]; inner = np.random.default_rng(seed + 1).permutation(n)[g]
    A, PM, PR = np.zeros(len(g), int), np.zeros(len(g)), np.zeros(len(g))
    for f in range(5):
        te = fold == f; tr = ~te
        if learned: (m0, m1), (r0, r1) = fit(Xm[tr], cm[tr], inner[tr], Xm[te]), fit(Xr[tr], cr[tr], inner[tr], Xr[te])
        else: m0, m1, r0, r1 = Xm[tr, 0], Xm[te, 0], Xr[tr, 0], Xr[te, 0]
        A[te] = act(m1, r1, tune(m0, r0, cm[tr], cr[tr], pen)); PM[te], PR[te] = m1, r1
    return A, PM, PR

# ---------------------------------------------------------------- main
def main(out="results_v2", n=None, model="3B", bs=16, ds=None, encode=None, make_lm=None, ce=None):
    os.makedirs(out, exist_ok=True); lo, hi = exp.DEV; hi = lo + n if n else hi
    qs, corpus = exp.load_data(lo, hi, ds); gold = [q["answer"] for q in qs]; Q = [q["question"] for q in qs]; N = len(qs)
    R = exp.Retrieval(corpus, encode); ce = ce or exp3.Reranker(); lm = make_lm(model) if make_lm else exp.LM(exp.MODELS[model], "float16")
    ref = [lm.name, lm.dtype]; ctx = lambda ids: "\n\n".join(f"[{i+1}] {corpus[j]}" for i, j in enumerate(ids))
    L = [f"# Smart-RAG v2: Answer, search or abstain on validation[{lo}:{hi}], {model}", ""]; say = lambda s="": (L.append(s), print(s, flush=True))
    title = [c.split(": ", 1)[0] for c in corpus]; by = {}
    for i, t in enumerate(title): by.setdefault(t, set()).add(i)
    gen = lambda key, p, m=24: exp.cached(out, f"dec_{key}", [ref, m, p], lambda: lm.generate(p, 1.0, bs, m))
    smp = lambda key, p: exp.cached(out, f"dec_{key}", [ref, K, TEMP, p], lambda: sample(lm, p, max(1, bs // 4)))

    closed = [lm.prompt(q) for q in Q]; mem, memS = gen("memory", closed), smp("memory_samples", closed); D = {}
    for cond in ("available", "removed"):
        ban = [set() if cond == "available" else set().union(*(by[title[i]] for i in q["gold"])) for q in qs]; x = max(map(len, ban))
        cut = lambda H, k: [[i for i in h if i not in b][:k] for h, b in zip(H, ban)]
        h1 = cut(R.top(qs, k=20 + x, hybrid=True), 20); s1 = score(ce, [[(q, i, corpus[i]) for i in p] for q, p in zip(Q, h1)])
        fq = [r["answer"].split("\n")[0].strip() or q for q, r in zip(Q, gen(f"{cond}_followup", [exp3.followup_prompt(lm, q, corpus[best(s, 1)[0]]) for q, s in zip(Q, s1)], 32))]
        h2 = cut(R.top([dict(q, question=f) for q, f in zip(qs, fq)], k=10 + x, hybrid=True), 10); s2 = score(ce, [[(f, i, corpus[i]) for i in p] for f, p in zip(fq, h2)])
        H = [uniq([v for p in zip(best(a, 8), best(b, 8)) for v in p])[:4] for a, b in zip(s1, s2)]; C = [ctx(h) for h in H]
        assert all(not set(h) & b for h, b in zip(H, ban))
        p = [lm.prompt(q, c) for q, c in zip(Q, C)]; a = gen(f"{cond}_answer", p); j = [judge_prompt(lm, q, c) for q, c in zip(Q, C)]
        D[cond] = dict(ans=a, S=smp(f"{cond}_samples", p), sup=R.support([r["answer"] for r in a], H), hits=H, fq=fq,
                       judge=exp.cached(out, f"dec_{cond}_judge", [ref, j], lambda: lm.yesno(j, bs)), told=gen(f"{cond}_told", [abstain_prompt(lm, q, c) for q, c in zip(Q, C)]),
                       ce1=[max(s.values()) for s in s1], ce2=[max(s.values()) for s in s2])

    # ---- one row per question and condition
    cols = lambda f: np.array([f(D[c], i) for c in D for i in range(N)], float); g = np.r_[np.arange(N), np.arange(N)]; avail = np.r_[np.ones(N, bool), np.zeros(N, bool)]
    cm = np.array([exp.correct(mem[i]["answer"], gold[i]) for i in g], bool); cr = cols(lambda d, i: exp.correct(d["ans"][i]["answer"], gold[i])).astype(bool)
    mc, ms = np.array([logit(mem[i]["conf"]) for i in g]), np.array([agree(mem[i]["answer"], memS[i]) for i in g]); yn = np.array([exp.is_yesno(Q[i]) for i in g], float)
    rc, su, rs = cols(lambda d, i: logit(d["ans"][i]["conf"])), cols(lambda d, i: d["sup"][i]), cols(lambda d, i: agree(d["ans"][i]["answer"], d["S"][i]))
    ju, c1, c2 = cols(lambda d, i: logit(d["judge"][i])), cols(lambda d, i: d["ce1"][i]), cols(lambda d, i: d["ce2"][i]); mr = cols(lambda d, i: same(mem[i]["answer"], d["ans"][i]["answer"]))
    X = lambda *a: np.stack(a, 1)
    rawm, rawr = np.array([mem[i]["conf"] for i in g]), cols(lambda d, i: .5 * d["ans"][i]["conf"] + .5 * d["sup"][i])
    told = cols(lambda d, i: exp.normalize(NOINFO) in exp.normalize(d["told"][i]["answer"])).astype(bool); ctold = cols(lambda d, i: exp.correct(d["told"][i]["answer"], gold[i])).astype(bool)
    S = {}                                             # name -> (actions, correct if searched)
    S["Always search, always answer"] = (np.ones(2 * N, int), cr)
    S["Original Smart-RAG rule (0.80 / 0.45)"] = (act(rawm, rawr, (exp.TAU_DIRECT, exp.TAU_ABSTAIN)), cr)
    S["Search, model told it may abstain"] = (np.where(told, 2, 1), ctold)
    S["A. Original scores, tuned cutoffs"] = (cross_fit(X(rawm), X(rawr), cm, cr, g, learned=False)[0], cr)
    feats = {"B. Learned: confidence only": (X(mc, yn), X(rc, su, yn)), "C. B + self-consistency": (X(mc, yn, ms), X(rc, su, yn, rs)),
             "D. C + evidence checks": (X(mc, yn, ms), X(rc, su, yn, rs, ju, c1, c2, mr))}
    prob = {}
    for k, (a, b) in feats.items(): A, pm, pr = cross_fit(a, b, cm, cr, g); S[k] = (A, cr); prob[k] = (pm, pr)

    say(f"{N} questions, each with its evidence available and with it removed ({2 * N} cases). Right +1, abstain 0, wrong -{PENALTY:g}, search -{SEARCH_COST:g}. "
        "Everything learned or tuned is scored on folds it never saw.\n")
    say(f"Memory answers right: {cm[:N].mean():.3f}. Searched answers right: {cr[avail].mean():.3f} with evidence, {cr[~avail].mean():.3f} without.\n")
    say("## Which signals know when the answer is right? (AUROC)"); say("| Signal | Memory answer | Searched answer |"); say("|---|---|---|"); u = slice(0, N)
    f3 = lambda v: f"{v:.3f}"; AU = exp.auroc
    say(f"| Token confidence | {f3(AU(mc[u], cm[u]))} | {f3(AU(rc, cr))} |"); say(f"| Self-consistency ({K} samples) | {f3(AU(ms[u], cm[u]))} | {f3(AU(rs, cr))} |")
    say(f"| Answer-evidence similarity | - | {f3(AU(su, cr))} |"); say(f"| 'Is this enough information?' check | - | {f3(AU(ju, cr))} |"); say(f"| Memory and search agree | - | {f3(AU(mr, cr))} |")
    for k, (pm, pr) in prob.items(): say(f"| {k} | {f3(AU(pm[u], cm[u]))} | {f3(AU(pr, cr))} |")
    say(f"\nEvidence available or removed, from the 'enough information' check alone: AUROC {f3(AU(ju, avail))}.\n")

    say("## Systems"); say("| System | Score | Right | Wrong | Abstained | Accuracy when it answers | From memory |"); say("|---|---|---|---|---|---|---|"); val = {}; right = {}
    for k, (a, c) in S.items():
        r = np.where(a == 0, cm, c & (a == 1)); right[k] = r; val[k] = value(a, cm, c); ans = a != 2
        say(f"| {k} | {val[k].mean():+.3f} | {r.mean():.3f} | {(ans & ~r).mean():.3f} | {(~ans).mean():.3f} | {r[ans].mean() if ans.any() else float('nan'):.3f} | {(a == 0).mean():.1%} |")
    say("\n## Does it abstain at the right time?"); say("| System | Abstains, evidence available | Abstains, evidence removed | Accuracy, evidence available | Wrong answers, evidence removed |"); say("|---|---|---|---|---|")
    for k, (a, c) in S.items(): say(f"| {k} | {(a[avail] == 2).mean():.3f} | {(a[~avail] == 2).mean():.3f} | {right[k][avail].mean():.3f} | {((a != 2) & ~right[k])[~avail].mean():.3f} |")

    say("\n## One change at a time (score, 95% bootstrap CI by question)"); names = list(S)
    for new, old in ((names[4 - 1], names[1]), (names[4], names[3]), (names[5], names[4]), (names[6], names[5]), (names[6], names[1]), (names[6], names[0]), (names[6], names[2])):
        d = (val[new] - val[old]).reshape(2, N).mean(0); lo_, hi_ = exp.boot_ci(d); say(f"- {new} vs {old}: {d.mean():+.3f} [{lo_:+.3f}, {hi_:+.3f}]")

    say("\n## If wrong answers cost more or less (system D)"); say("| Cost of a wrong answer | Right | Wrong | Abstained | Accuracy when it answers | From memory |"); say("|---|---|---|---|---|---|")
    for pen in (.5, 1, 2, 4):
        a = cross_fit(*feats[names[6]], cm, cr, g, pen=pen)[0]; r = np.where(a == 0, cm, cr & (a == 1)); w = a != 2
        say(f"| {pen:g} | {r.mean():.3f} | {(w & ~r).mean():.3f} | {(~w).mean():.3f} | {r[w].mean() if w.any() else float('nan'):.3f} | {(a == 0).mean():.1%} |")
    say("\nHalf the cases have their evidence removed on purpose, so overall accuracy here is not comparable with earlier reports. The 'evidence available' column is.")
    A = S[names[6]][0]; lab = ["memory", "search", "abstain"]
    json.dump(dict(rows=[dict(question=Q[i], gold=gold[i], evidence=c, action=lab[A[r]], memory=mem[i]["answer"], searched=D[c]["ans"][i]["answer"], p_memory=float(prob[names[6]][0][r]),
        p_search=float(prob[names[6]][1][r]), followup=D[c]["fq"][i], hits=D[c]["hits"][i]) for r, (c, i) in enumerate((c, i) for c in D for i in range(N))],
        features=dict(memory=feats[names[6]][0].tolist(), search=feats[names[6]][1].tolist(), memory_right=cm.tolist(), search_right=cr.tolist(), question=g.tolist())), open(f"{out}/decision_rows.json", "w"))
    open(f"{out}/REPORT_decision.md", "w").write("\n".join(L) + "\n"); return S, D

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_v2"); ap.add_argument("--n", type=int)
    ap.add_argument("--model", default="3B"); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args(); main(a.out, a.n, a.model, a.bs)
