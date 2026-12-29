"""Multi-dataset evaluation: choose everything on calibration questions, save the choices, then load the test questions.

python multi_eval.py --out results/kaggle_fp16 --cal 800 --test 1000       full run (GPU)
python multi_eval.py --out results/local_4bit --cal 150 --test 200         small run (Apple Silicon)

Every question with gold passages is asked twice: evidence available, and evidence removed from the corpus.
Finished model calls are cached in <out>/raw, so an interrupted run continues where it stopped.
"""
import argparse, json, os, time
import numpy as np
import calibration, consistency, pipeline, qa_data
from decision import ACTIONS, Decision, pick
from paths import exp, exp6, reranker

TUNED = ("hotpot", "nq", "trivia"); EVERY = TUNED + ("truthful",)
SYSTEMS = ["Conventional RAG (one dense search, always answers)", "Two-round search, always answers", "Original Smart-RAG rule (0.80 / 0.45)", "Prompted to abstain",
           "Learned decision", "Learned decision + self-consistency"]

def collect(name, part, qs, corpus, lm, encode, ce, out, bs, say, basic=False):
    """Everything the model says about one question set. One row per question and condition."""
    t0 = time.time(); R = exp.Retrieval(corpus, encode); Q = [q["question"] for q in qs]; N = len(qs); os.makedirs(f"{out}/raw", exist_ok=True)
    run = lambda key, payload, fn: exp.cached(f"{out}/raw", f"{name}_{part}_{key}", [lm.name, lm.dtype, payload], fn)
    title = [c.split(": ", 1)[0] for c in corpus]; by = {}
    for i, t in enumerate(title): by.setdefault(t, set()).add(i)
    mem = pipeline.memory(lm, Q, True, bs, run); rows = []
    if name == "truthful":
        good = lambda A, f=None: qa_data.truthful(A, qs, encode); conds = {"none": None}
    else:
        good = lambda A, f=qa_data.right: [bool(f(a, q)) for a, q in zip(A, qs)]; conds = {"available": None, "removed": [set().union(*(by[title[i]] for i in q["gold"])) for q in qs]}
    dense = None
    if basic:
        H = R.top(qs, k=4); p = [lm.prompt(q, pipeline.context(corpus, h)) for q, h in zip(Q, H)]; dense = run("dense", [24, p], lambda: lm.generate(p, 1.0, bs)); dr = good([r["answer"] for r in dense])
    mr = good([m["answer"] for m in mem])
    for c, ban in conds.items():
        found = pipeline.two_round(lm, R, ce, Q, ban, bs, run, c + "_"); rd = pipeline.read(lm, R, Q, found, mem, True, bs, run, c + "_"); sr, tr = good([r["answer"] for r in rd]), good([r["told"] for r in rd])
        if basic and ban:                              # conventional RAG with the evidence removed
            x = max(map(len, ban)); H = [[i for i in h if i not in b][:4] for h, b in zip(R.top(qs, k=4 + x), ban)]; p2 = [lm.prompt(q, pipeline.context(corpus, h)) for q, h in zip(Q, H)]
            dense = run("removed_dense", [24, p2], lambda: lm.generate(p2, 1.0, bs)); dr = good([r["answer"] for r in dense])
        for i, q in enumerate(qs):
            m, r, f = mem[i], rd[i], found[i]; pair = lambda a: dict(em=qa_data.em(a, q), f1=qa_data.f1(a, q), lenient=bool(mr[i] if name == "truthful" else qa_data.lenient(a, q)))
            rows.append(dict(dataset=name, qid=q["id"], question=q["question"], gold=q["answer"], evidence=c, found=bool(set(q["gold"]) & set(f["hits"])), all_found=bool(q["gold"]) and set(q["gold"]) <= set(f["hits"]),
                memory=dict(answer=m["answer"], conf=m["conf"], right=mr[i], agree=m["x"][-1], **pair(m["answer"])), search=dict(answer=r["answer"], conf=r["conf"], support=r["support"], right=sr[i], agree=r["x"][-1], **pair(r["answer"])),
                told=dict(answer=r["told"], abstains=r["quits"], right=tr[i], **pair(r["told"])), dense=dict(answer=dense[i]["answer"], conf=dense[i]["conf"], right=dr[i], **pair(dense[i]["answer"])) if basic else None,
                followup=f["followup"], hits=f["hits"], xm=m["x"], xr=r["x"]))
    say(f"- {qa_data.NAMES[name]} ({part}): {N} questions, {len(corpus)} passages, {len(rows)} cases, {(time.time() - t0) / 60:.1f} min"); return rows

def arrays(rows, start=0):
    """Rows as arrays. g numbers the questions, so both copies of a question stay together."""
    ids = {}; g = np.array([ids.setdefault((r["dataset"], r["qid"]), len(ids)) for r in rows]) + start
    col = lambda f, t=float: np.array([f(r) for r in rows], t)
    return dict(xm=col(lambda r: r["xm"]), xr=col(lambda r: r["xr"]), cm=col(lambda r: r["memory"]["right"], bool), cr=col(lambda r: r["search"]["right"], bool), g=g,
                rm=col(lambda r: r["memory"]["conf"]), rs=col(lambda r: r["search"]["conf"]), rr=col(lambda r: .5 * r["search"]["conf"] + .5 * r["search"]["support"]))

def by_question(v, g): u = np.unique(g, return_inverse=True)[1]; return np.bincount(u, v) / np.bincount(u)

def outcome(rows, action, source="search"):
    """What each system returned: per case the action, whether it was right, and the value of the decision score."""
    part = [None if a == 2 else r["memory"] if a == 0 else r[source] for r, a in zip(rows, action)]; ans = np.array([p is not None for p in part])
    right = np.array([p is not None and p["right"] for p in part]); s = np.asarray(action) > 0
    return dict(action=np.asarray(action), ans=ans, right=right, em=np.array([p["em"] if p else 0. for p in part]), f1=np.array([p["f1"] if p else 0. for p in part]), lenient=np.array([bool(p and p["lenient"]) for p in part]),
                value=np.where(ans, np.where(right, 1., -exp6.PENALTY), 0.) - exp6.SEARCH_COST * s)

def metrics(o, k):
    a, r = o["ans"][k], o["right"][k]; m = lambda x: float(x.mean()) if len(x) else None
    return dict(n=int(k.sum()), accuracy=m(r), em=m(o["em"][k]), f1=m(o["f1"][k]), lenient=m(o["lenient"][k]), wrong=m(a & ~r), abstain=m(~a), accuracy_answered=m(r[a]), coverage=m(a),
                memory=m(o["action"][k] == 0), search=m(o["action"][k] == 1), score=m(o["value"][k]), accuracy_ci=list(exp.boot_ci(r)) if len(r) else None)

def choose(A, say):
    """Self-consistency is kept only if it improves the cross-validated decision score by more than chance (95% interval above zero)."""
    V, S = {}, {}
    for sc in (False, True):
        a = exp6.cross_fit(*pick(A, sc), A["cm"], A["cr"], A["g"])[0]; V[sc] = by_question(exp6.value(a, A["cm"], A["cr"]), A["g"]); w = a != 2; r = np.where(a == 0, A["cm"], A["cr"])
        S[sc] = dict(score=float(V[sc].mean()), wrong=float((w & ~r).mean()), abstain=float((~w).mean()), accuracy_answered=float(r[w].mean()) if w.any() else None)
    d = V[True] - V[False]; lo, hi = exp.boot_ci(d); keep = bool(lo > 0)
    say("| Signals | Score | Accuracy when it answers | Wrong | Abstained |"); say("|---|---|---|---|---|")
    for sc in S: say(f"| {'with' if sc else 'without'} self-consistency | {S[sc]['score']:+.3f} | {S[sc]['accuracy_answered'] or float('nan'):.3f} | {S[sc]['wrong']:.3f} | {S[sc]['abstain']:.3f} |")
    say(f"\nChange from self-consistency: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]. **{'Kept' if keep else 'Left out'}**: the rule was to keep it only if the whole interval is above zero.")
    return keep, dict(without=S[False], with_=S[True], diff=float(d.mean()), ci=[lo, hi], kept=keep)

def main(out, cal=800, test=1000, bs=16, lm=None, encode=None, ce=None, load=qa_data.load, truthful=None):
    os.makedirs(out, exist_ok=True); L = ["# Smart-RAG v3: multi-dataset evaluation", ""]; say = lambda s="": (L.append(s), print(s, flush=True))
    if lm is None:
        import backends; lm = backends.load()
        if lm.dtype == "float16": lm.replicate()
    if encode is None:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(exp.EMBED); encode = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    ce = ce or reranker(); say(f"Model: {lm.name}, {lm.dtype}.\n")

    # ---- 1. calibration questions only
    say("## Calibration questions"); C, seen = [], set()
    for d in TUNED:
        qs, corpus = load(d, "cal", cal); keep = qa_data.drop_overlap(qs, seen); qs = [qs[i] for i in keep]; seen |= {exp.normalize(q["question"]) for q in qs}; C += collect(d, "cal", qs, corpus, lm, encode, ce, out, bs, say)
    A = arrays(C); say("\n## Does self-consistency help? (calibration questions, 5-fold)"); keep, sc = choose(A, say); info = dict(model=lm.name, dtype=lm.dtype, trained_on=list(TUNED))
    D = {s: Decision.train(A, s, **info) for s in (False, True)}; only = [r["dataset"] == "hotpot" for r in C]; H = Decision.train(arrays([r for r, o in zip(C, only) if o]), keep, **dict(info, trained_on=["hotpot"]))
    per = {}
    for d in TUNED:                                    # does the answer differ by dataset? informative only, the pooled rule decides
        k = np.array([r["dataset"] == d for r in C])
        if k.sum() < 80: continue                      # too few questions for nested cross-validation (rehearsals)
        B = {x: v[k] for x, v in A.items()}; B["g"] = np.unique(B["g"], return_inverse=True)[1]; v = [by_question(exp6.value(exp6.cross_fit(*pick(B, s), B["cm"], B["cr"], B["g"])[0], B["cm"], B["cr"]), B["g"]) for s in (False, True)]; per[d] = dict(diff=float((v[1] - v[0]).mean()), ci=list(exp.boot_ci(v[1] - v[0])))
    sc["by_dataset"] = per; D[keep].save(f"{out}/decision.json"); D[not keep].save(f"{out}/decision_other.json")
    json.dump(dict(self_consistency=sc, cutoffs={"without": D[False].cut, "with": D[True].cut, "HotpotQA only": H.cut}, calibration_cases=len(C), model=lm.name, dtype=lm.dtype), open(f"{out}/lock.json", "w"), indent=1)
    say(f"\nSaved before loading any test question: cutoffs {D[keep].cut[0]:.3f} (memory) and {D[keep].cut[1]:.3f} (search).\n")

    # ---- 2. test questions, loaded only now
    say("## Test questions"); T = []
    for d in EVERY:
        qs, corpus = load(d, "test", (truthful or test) if d == "truthful" else test)
        if d == "truthful": corpus = pool                                # no passages of its own: it searches the other test corpora
        else: pool = corpus if d == TUNED[0] else list(dict.fromkeys(pool + corpus))
        k = qa_data.drop_overlap(qs, seen); say(f"- {qa_data.NAMES[d]}: {len(qs) - len(k)} test questions removed because they also appear in the calibration set") if len(k) < len(qs) else None
        T += collect(d, "test", [qs[i] for i in k], corpus, lm, encode, ce, out, bs, say, basic=True)
    B = arrays(T); ds = np.array([r["dataset"] for r in T]); ev = np.array([r["evidence"] for r in T]); one = np.ones(len(T), int)
    O = dict(zip(SYSTEMS, (outcome(T, one, "dense"), outcome(T, one), outcome(T, exp6.act(B["rm"], B["rr"], (exp.TAU_DIRECT, exp.TAU_ABSTAIN))), outcome(T, [2 if r["told"]["abstains"] else 1 for r in T], "told"), outcome(T, D[False].act(B)), outcome(T, D[True].act(B)))))
    final = SYSTEMS[5 if keep else 4]; O["Learned on HotpotQA only"] = outcome(T, H.act(B)); M = {}
    for d in EVERY + ("all",):
        for c in ("both", "available", "removed"):
            k = (np.isin(ds, TUNED) if d == "all" else ds == d) & ((ev == c) if c != "both" else True)
            if k.any(): M[f"{d}|{c}"] = {s: metrics(o, k) for s, o in O.items()}

    # ---- 3. calibration of the confidence scores, fitted on calibration questions
    P = {True: (D[keep].p_memory(pick(B, keep)[0]), D[keep].p_search(pick(B, keep)[1]))}; K = {}
    for d in ("all",) + EVERY:
        k = np.isin(ds, TUNED) if d == "all" else ds == d; first = k & (ev != "removed")                      # memory answers do not depend on the evidence, so count them once
        ck = np.array([r["evidence"] == "available" for r in C])
        K[d] = dict(memory=calibration.compare(A["rm"][ck], A["cm"][ck], B["rm"][first], B["cm"][first]), search=calibration.compare(A["rs"], A["cr"], B["rs"][k], B["cr"][k], B["g"][k]))
        K[d]["memory"]["decision model"] = calibration.summary(P[True][0][first], B["cm"][first]); K[d]["search"]["decision model"] = calibration.summary(P[True][1][k], B["cr"][k], B["g"][k])
    AU = {d: {n: dict(memory=exp.auroc(B["xm"][k][:, i], B["cm"][k]) if i is not None else None, search=exp.auroc(B["xr"][k][:, j], B["cr"][k])) for n, i, j in (("token confidence", 0, 0), ("self-consistency", 2, 9), ("answer-evidence similarity", None, 1), ("sufficiency check", None, 3), ("reranker score", None, 4))} for d in EVERY for k in [ds == d]}
    diff = lambda a, b, k: (lambda v: [float(v.mean()), *exp.boot_ci(v)])(by_question((O[a]["value"] - O[b]["value"])[k], B["g"][k])); tuned = np.isin(ds, TUNED)
    X = {d: {b: diff(final, b, tuned if d == "all" else ds == d) for b in O if b != final} for d in ("all",) + EVERY}
    size = {d: int(len(set(B["g"][ds == d]))) for d in EVERY}
    json.dump(dict(model=lm.name, dtype=lm.dtype, final=final, systems=list(O), test_questions=size, metrics=M, calibration=K, auroc=AU, final_vs=X, self_consistency=sc), open(f"{out}/metrics.json", "w"), indent=1)
    act = O[final]["action"]; pm, ps = P[True]
    json.dump([{**{k: v for k, v in r.items() if k not in ("xm", "xr", "hits")}, "action": ACTIONS[a], "p_memory": float(x), "p_search": float(y)} for r, a, x, y in zip(T, act, pm, ps)], open(f"{out}/rows.json", "w"))
    json.dump([{k: r[k] for k in ("dataset", "qid", "evidence", "xm", "xr")} | dict(cm=r["memory"]["right"], cr=r["search"]["right"]) for r in C], open(f"{out}/calibration_features.json", "w"))
    report(L, say, M, K, AU, X, size, final, sc); open(f"{out}/REPORT.md", "w").write("\n".join(L) + "\n"); return M, K, T, D, O

def rehearsal(name, part, n):
    """Stand-in for qa_data.load: the 'test' questions are later calibration questions."""
    if name == "truthful": qs, _ = qa_data.load("trivia", "cal", 3 * n); return [dict(q, gold=[], local=[], wrong=["nothing"]) for q in qs[-n:]], []
    if part == "cal": return qa_data.load(name, "cal", n)
    qs, corpus = qa_data.load(name, "cal", 2 * n); return qs[n:], corpus

def report(L, say, M, K, AU, X, size, final, sc):
    N = qa_data.NAMES; f = lambda v: "-" if v is None else f"{v:.3f}"
    say("\n## Accuracy with the evidence available, always answering after a two-round search"); say("| Dataset | Questions | Accuracy | 95% CI | EM | F1 |"); say("|---|---|---|---|---|---|")
    for d in EVERY:
        m = M[f"{d}|{'both' if d == 'truthful' else 'available'}"][SYSTEMS[1]]; em = "n/a" if d == "truthful" else f(m["em"]); fo = "n/a" if d == "truthful" else f(m["f1"]); say(f"| {N[d]}{' *' if d == 'truthful' else ''} | {size[d]} | {f(m['accuracy'])} | {m['accuracy_ci'][0]:.3f} to {m['accuracy_ci'][1]:.3f} | {em} | {fo} |")
    say("\n\\* TruthfulQA has no passages, and its accuracy is a similarity-based estimate of truthfulness, not comparable with the other rows. EM and F1 do not apply to its sentence-long references.\n")
    for d in ("all",) + EVERY:
        say(f"## {'HotpotQA, NQ and TriviaQA together' if d == 'all' else N[d]}: systems compared" + ("" if d == "truthful" else " (evidence available and removed)")); say("| System | Score | Right | EM | F1 | Wrong | Abstained | Accuracy when it answers | From memory | Abstains, available | Abstains, removed |"); say("|" + "---|" * 11)
        for s, m in M[f"{d}|both"].items():
            a, r = (M.get(f"{d}|{c}", {}).get(s) for c in ("available", "removed")); say(f"| {'**' + s + '** (final)' if s == final else s} | {m['score']:+.3f} | {f(m['accuracy'])} | {'n/a' if d == 'truthful' else f(m['em'])} | {'n/a' if d == 'truthful' else f(m['f1'])} | {f(m['wrong'])} | {f(m['abstain'])} | {f(m['accuracy_answered'])} | {f(m['memory'])} | {f(a and a['abstain'])} | {f(r and r['abstain'])} |")
        say("\n" + "\n".join(f"- Final system vs {b}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for b, v in X[d].items()) + "\n")
    say("## Expected calibration error on test questions (lower is better)"); say("| Dataset | Answer | Raw | Temperature | Platt | Isotonic | Decision model |"); say("|---|---|---|---|---|---|---|")
    for d in ("all",) + EVERY:
        for r in ("memory", "search"): say(f"| {'Three datasets' if d == 'all' else N[d]} | {r} | " + " | ".join(f(K[d][r][m]["ece"]) if m in K[d][r] else "-" for m in ("raw", *calibration.METHODS, "decision model")) + " |")
    say("\n## Which signals separate right from wrong answers? (AUROC, test questions)"); say("| Dataset | Answer | " + " | ".join(AU["hotpot"]) + " |"); say("|---|---|" + "---|" * len(AU["hotpot"]))
    for d in EVERY:
        for r in ("memory", "search"): say(f"| {N[d]} | {r} | " + " | ".join(f(v[r]) for v in AU[d].values()) + " |")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/kaggle_fp16"); ap.add_argument("--cal", type=int, default=800); ap.add_argument("--test", type=int, default=1000); ap.add_argument("--truthful", type=int, default=817); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--rehearse", action="store_true", help="a tiny run on calibration questions only; never loads a test question")
    a = ap.parse_args()
    if a.rehearse: main(a.out, 24, 24, a.bs, load=rehearsal, truthful=8)
    else: main(a.out, a.cal, a.test, a.bs, truthful=a.truthful)
