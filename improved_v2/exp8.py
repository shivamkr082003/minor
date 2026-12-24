"""Smart-RAG v2, Final: choose everything on dev, write the choices to disk, then run the held-out test once.

Calibration: dev questions 600-1400, minus any whose evidence the fine-tuned model studied.
Test: validation[1400:2400]. --rehearse runs the same code on small dev slices and never loads the test split.
"""
import argparse, gc, json, os, zipfile
import numpy as np
import exp, exp3, exp6
from exp3 import best, uniq, score

FEATURES = {"without the 'can't answer' signal": 6, "with the 'can't answer' signal": 9}      # number of search columns used
HALVES = ("available", "removed")

def load_split(lo, hi, final, ds=None):
    if not final: return exp.load_data(lo, hi, ds)
    if ds is None:
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[{lo}:{hi}]")
    return exp.load_data(0, 0, ds)                       # rows are passed in, so only the parsing is reused

def find_adapter(root="/kaggle/input", work="adapter"):
    """Any folder or zip with LoRA weights will do. Round 2 is recognised by its number of training steps (round 1 had 2802)."""
    def folders(top):
        return [d for d, _, f in os.walk(top, followlinks=True) if "adapter_config.json" in f and any(x.startswith("adapter_model") for x in f) and "_partial" not in d and "smoke" not in d]
    def steps(d):
        try: return json.load(open(d + "/train.json"))["steps"]
        except (OSError, KeyError, ValueError): return -1
    found = folders(root)
    if not any(steps(d) > 5000 for d in found):
        for d, _, f in os.walk(root, followlinks=True):
            for z in f:
                if z.endswith(".zip") and "adapter" in z: zipfile.ZipFile(os.path.join(d, z)).extractall(os.path.join(work, z[:-4]))
        found += folders(work)
    for d in found: print(f"  weights: {d} ({steps(d)} training steps)")
    good = [d for d in found if steps(d) > 5000]
    if good: return good[0]
    print("Inputs attached to this notebook:")
    seen = [os.path.join(d, x) for d, _, f in os.walk(root, followlinks=True) for x in f]
    print("\n".join("  " + x for x in seen[:40]) or "  none: nothing has been added with Add Input")
    raise SystemExit("Round 2 weights not found. " + ("Only round 1 or unknown weights are attached. " if found else "") + "Use Add Input to add the output of the round 2 notebook.")

class Split:
    """Questions, passages and searches of one split. Searches are written by the original model and shared by both readers."""
    def __init__(self, name, qs, corpus, use, encode, ce, out, bs):
        self.name, self.all, self.corpus, self.out, self.bs, self.ce = name, qs, corpus, out, bs, ce
        self.qs = [qs[i] for i in use]; self.gold = [q["answer"] for q in self.qs]; self.Q = [q["question"] for q in self.qs]; self.N = len(self.qs)
        self.R = exp.Retrieval(corpus, encode); self.S = {}
        self.title = [c.split(": ", 1)[0] for c in corpus]; self.by = {}
        for i, t in enumerate(self.title): self.by.setdefault(t, set()).add(i)

    def ctx(self, ids): return "\n\n".join(f"[{i+1}] {self.corpus[j]}" for i, j in enumerate(ids))
    def gen(self, lm, tag, key, p, m=24, pen=1.0): return exp.cached(self.out, f"final_{self.name}_{tag}_{key}", [lm.name, lm.dtype, tag, m, pen, p], lambda: lm.generate(p, pen, self.bs, m))
    def ok(self, rows, f=exp.correct): return np.array([f(r["answer"], g) for r, g in zip(rows, self.gold)], bool)

    def search(self, lm):
        self.basic = self.R.top(self.qs, k=4, hybrid=True)
        for c in HALVES:
            ban = [set() if c == "available" else set().union(*(self.by[self.title[i]] for i in q["gold"])) for q in self.qs]; x = max(map(len, ban))
            cut = lambda H, k: [[i for i in h if i not in b][:k] for h, b in zip(H, ban)]; sc = lambda q, H: score(self.ce, [[(a, i, self.corpus[i]) for i in p] for a, p in zip(q, H)])
            s1 = sc(self.Q, cut(self.R.top(self.qs, k=20 + x, hybrid=True), 20))
            r = self.gen(lm, "3B", c + "_followup", [exp3.followup_prompt(lm, q, self.corpus[best(s, 1)[0]]) for q, s in zip(self.Q, s1)], 32)
            fq = [y["answer"].split("\n")[0].strip() or q for q, y in zip(self.Q, r)]
            s2 = sc(fq, cut(self.R.top([dict(q, question=f) for q, f in zip(self.qs, fq)], k=10 + x, hybrid=True), 10))
            H = [uniq([v for p in zip(best(a, 8), best(b, 8)) for v in p])[:4] for a, b in zip(s1, s2)]; assert all(not set(h) & b for h, b in zip(H, ban))
            self.S[c] = dict(hits=H, ce1=[max(s.values()) for s in s1], ce2=[max(s.values()) for s in s2])

    def read(self, lm, tag):
        """Everything one reader model says about this split, as arrays with one row per question and condition."""
        mem = self.gen(lm, tag, "memory", [lm.prompt(q) for q in self.Q]); rows, info = [], dict(mem=mem)
        for c in HALVES:
            H = self.S[c]["hits"]; C = [self.ctx(h) for h in H]; a = self.gen(lm, tag, c + "_answer", [lm.prompt(q, x) for q, x in zip(self.Q, C)])
            t = self.gen(lm, tag, c + "_told", [exp6.abstain_prompt(lm, q, x) for q, x in zip(self.Q, C)]); j = [exp6.judge_prompt(lm, q, x) for q, x in zip(self.Q, C)]
            j = exp.cached(self.out, f"final_{self.name}_{tag}_{c}_judge", [lm.name, lm.dtype, tag, j], lambda: lm.yesno(j, self.bs)); sup = self.R.support([r["answer"] for r in a], H); info[c] = a
            for i in range(self.N):
                quit_ = exp.normalize(exp6.NOINFO) in exp.normalize(t[i]["answer"]); m, s = mem[i]["answer"], a[i]["answer"]; yn = float(exp.is_yesno(self.Q[i]))
                rows.append(dict(xm=[exp6.logit(mem[i]["conf"]), yn],
                    xr=[exp6.logit(a[i]["conf"]), sup[i], yn, exp6.logit(j[i]), max(self.S[c]["ce1"][i], self.S[c]["ce2"][i]), exp6.same(m, s), float(quit_), 0.0 if quit_ else exp6.same(t[i]["answer"], s), exp6.logit(t[i]["conf"])],
                    cm=exp.correct(m, self.gold[i]), cr=exp.correct(s, self.gold[i]), told=quit_, ct=exp.correct(t[i]["answer"], self.gold[i]), rm=mem[i]["conf"], rr=.5 * a[i]["conf"] + .5 * sup[i]))
        A = {k: np.array([r[k] for r in rows]) for k in rows[0]}; A["g"] = np.r_[np.arange(self.N), np.arange(self.N)]; A["info"] = info
        for k in ("cm", "cr", "told", "ct"): A[k] = A[k].astype(bool)
        return A

def small_baseline(sp, lm):
    """The original repository's two systems (0.5B, MiniLM top-4, shipped repetition penalty)."""
    pen = lm.default_penalty; H = sp.R.top(sp.qs, k=4); cl = sp.gen(lm, "0.5B", "closed", [lm.prompt(q) for q in sp.Q], 24, pen)
    de = sp.gen(lm, "0.5B", "dense", [lm.prompt(q, sp.ctx(h)) for q, h in zip(sp.Q, H)], 24, pen); sup = sp.R.support([r["answer"] for r in de], H)
    a = exp6.act(np.array([r["conf"] for r in cl]), np.array([.5 * r["conf"] + .5 * s for r, s in zip(de, sup)]), (exp.TAU_DIRECT, exp.TAU_ABSTAIN))
    return sp.ok(de), np.where(a == 0, sp.ok(cl), sp.ok(de) & (a == 1)), a

def free(lm):
    lm.model, lm.replicas = None, (); gc.collect()
    if lm.torch.cuda.is_available(): lm.torch.cuda.empty_cache()

def main(out="results_v2", rehearse=False, bs=16, adapter=None, ds=None, encode=None, make_lm=None, ce=None, attach=None, devices=None, sizes=None):
    os.makedirs(out, exist_ok=True); ds = ds or {}; make_lm = make_lm or (lambda m: exp.LM(exp.MODELS[m], "float32" if m == "0.5B" else "float16"))
    if attach is None:
        adapter = adapter or find_adapter(); print("Fine-tuned weights:", adapter, flush=True)
        def attach(m):
            from peft import PeftModel
            b = PeftModel.from_pretrained(m, adapter).get_base_model().eval()
            up = [float(w.detach().float().abs().sum()) for n, w in b.named_parameters() if "lora_B" in n]
            assert up and all(x > 0 for x in up), "the fine-tuned weights did not load"
            return b
    a, z = sizes or ((400, 800) if rehearse else (400, 1400)); studied = ds.get("studied", 200)
    qs, corpus = exp.load_data(a, z, ds.get("dev")); known = {corpus[i].split(": ", 1)[0] for q in qs[:studied] for i in q["local"]}
    fresh = lambda Q, C: [i for i, q in enumerate(Q) if not {C[j].split(": ", 1)[0] for j in q["gold"]} & known]
    pool = [i for i in fresh(qs, corpus) if i >= studied]; ce = ce or exp3.Reranker()
    use = pool if not rehearse else pool[:40]; cal = Split("rehearse_cal" if rehearse else "cal", qs, corpus, use, encode, ce, out, bs)
    L = ["# Smart-RAG v2: Final test" + (" (REHEARSAL on dev, numbers mean nothing)" if rehearse else ""), ""]; say = lambda s="": (L.append(s), print(s, flush=True))

    # ---- 1. dev only: collect, choose, lock
    lm = make_lm("3B"); lm.replicate(devices); cal.search(lm); D = {"original 3B": cal.read(lm, "3B")}
    lm.model = attach(lm.model); lm.replicas = [attach(m) for m in lm.replicas]; D["fine-tuned 3B"] = cal.read(lm, "ft"); free(lm)
    val = lambda A, a, c=None: exp6.value(a, A["cm"], A["cr"] if c is None else c)
    say("## Choices made on dev"); say(f"{cal.N} calibration questions, none about passages the model studied, each with its evidence available and removed. Scores are cross-validated.\n")
    say("| Reader | Signals | Score | Accuracy when it answers | Abstained |"); say("|---|---|---|---|---|"); pick = {}
    for r, A in D.items():
        for f, k in FEATURES.items():
            x = exp6.cross_fit(A["xm"], A["xr"][:, :k], A["cm"], A["cr"], A["g"])[0]; v = val(A, x).mean(); w = x != 2; right = np.where(x == 0, A["cm"], A["cr"])
            pick[r, f] = v; say(f"| {r} | {f} | {v:+.3f} | {right[w].mean() if w.any() else float('nan'):.3f} | {(~w).mean():.3f} |")
    best_f = {r: max(FEATURES, key=lambda f: pick[r, f]) for r in D}; reader = max(D, key=lambda r: pick[r, best_f[r]])
    inner = np.random.default_rng(1).permutation(cal.N)[D[reader]["g"]]; lock = dict(reader=reader, features=best_f, penalty=exp6.PENALTY, search_cost=exp6.SEARCH_COST, calibration=cal.N, cutoffs={})
    for r, A in D.items():
        k = FEATURES[best_f[r]]; pm, pr_ = exp6.fit(A["xm"], A["cm"], inner, A["xm"])[0], exp6.fit(A["xr"][:, :k], A["cr"], inner, A["xr"][:, :k])[0]
        lock["cutoffs"][r] = [float(t) for t in exp6.tune(pm, pr_, A["cm"], A["cr"])]
    json.dump(lock, open(f"{out}/final_lock{'_rehearse' if rehearse else ''}.json", "w"), indent=1)
    say(f"\nLocked before loading the test questions: **{reader}**, {best_f[reader]}, cutoffs {', '.join(f'{t:.3f}' for t in lock['cutoffs'][reader])} (memory, search).\n")

    # ---- 2. the test split, loaded only now
    lo, hi = (800, 1000) if rehearse else (1400, 2400); tq, tc = load_split(lo, hi, not rehearse, ds.get("test"))
    tu = list(range(len(tq))) if not rehearse else list(range(min(40, len(tq)))); test = Split("rehearse_test" if rehearse else "test", tq, tc, tu, encode, ce, out, bs)
    lm = make_lm("3B"); lm.replicate(devices); test.search(lm); T = {"original 3B": test.read(lm, "3B")}; basic = test.ok(test.gen(lm, "3B", "basic", [lm.prompt(q, test.ctx(h)) for q, h in zip(test.Q, test.basic)]))
    lm.model = attach(lm.model); lm.replicas = [attach(m) for m in lm.replicas]; T["fine-tuned 3B"] = test.read(lm, "ft"); free(lm)
    lm = make_lm("0.5B"); lm.replicate(devices); sb, ss, sa = small_baseline(test, lm); free(lm)

    n = test.N; av = slice(0, n); bg = np.mean([set(q["gold"]) <= set(h) for q, h in zip(test.qs, test.S["available"]["hits"])]); bg0 = np.mean([set(q["gold"]) <= set(h) for q, h in zip(test.qs, test.basic)])
    say(f"## Held-out results: validation[{lo}:{hi}], {n} questions" + (f" ({n - len(fresh(test.qs, tc))} mention a passage title the model studied)" if n else "") + "\n")
    say("### Accuracy with the evidence available"); say("| System | Accuracy | 95% CI |"); say("|---|---|---|"); O, F = T["original 3B"], T["fine-tuned 3B"]
    rows = [("Original project: baseline RAG (0.5B)", sb), ("Original project: Smart-RAG (0.5B)", ss), ("3B from memory", O["cm"][av]), ("Fine-tuned 3B from memory", F["cm"][av]),
            ("3B + basic search", basic), ("3B + Step 3 search", O["cr"][av]), ("Fine-tuned 3B + Step 3 search", F["cr"][av])]
    for t, x in rows: c = exp.boot_ci(x); say(f"| {t} | {x.mean():.3f} | {c[0]:.3f} to {c[1]:.3f} |")
    say(f"\nBoth gold paragraphs found: basic search {bg0:.3f}, Step 3 search {bg:.3f}.\n")
    P = exp.paired
    for t, x, y in (("Step 3 search vs basic search (3B)", O["cr"][av], basic), ("Fine-tuned vs original reader (Step 3 search)", F["cr"][av], O["cr"][av]), ("Fine-tuned 3B + Step 3 search vs original baseline RAG", F["cr"][av], sb)): say(f"- {t}: {exp.pr(P(x, y))}")

    say("\n### Answer, search or abstain (evidence available and removed)"); say("| System | Score | Right | Wrong | Abstained | Accuracy when it answers | From memory | Abstains, evidence available | Abstains, evidence removed |"); say("|---|---|---|---|---|---|---|---|---|")
    S = {}
    for r, A in T.items():
        k = FEATURES[best_f[r]]; C = D[r]; pm, pr_ = exp6.fit(C["xm"], C["cm"], inner, A["xm"])[1], exp6.fit(C["xr"][:, :k], C["cr"], inner, A["xr"][:, :k])[1]
        S[f"{r}: always search, always answer"] = (A, np.ones(2 * n, int), A["cr"]); S[f"{r}: original Smart-RAG rule"] = (A, exp6.act(A["rm"], A["rr"], (exp.TAU_DIRECT, exp.TAU_ABSTAIN)), A["cr"])
        S[f"{r}: told it may abstain"] = (A, np.where(A["told"], 2, 1), A["ct"]); S[f"{r}: learned decision"] = (A, exp6.act(pm, pr_, lock["cutoffs"][r]), A["cr"])
    V, final = {}, f"{reader}: learned decision"
    for t, (A, x, c) in S.items():
        w = x != 2; right = np.where(x == 0, A["cm"], c & (x == 1)); V[t] = exp6.value(x, A["cm"], c); q = w.mean()
        say(f"| {'**' + t + '** (final)' if t == final else t} | {V[t].mean():+.3f} | {right.mean():.3f} | {(w & ~right).mean():.3f} | {1 - q:.3f} | {right[w].mean() if w.any() else float('nan'):.3f} | {(x == 0).mean():.1%} | {(~w)[:n].mean():.3f} | {(~w)[n:].mean():.3f} |")
    say()
    for o in (f"{reader}: original Smart-RAG rule", f"{reader}: always search, always answer", f"{reader}: told it may abstain"):
        d = (V[final] - V[o]).reshape(2, n).mean(0); c = exp.boot_ci(d); say(f"- Final system vs {o}: {d.mean():+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]")
    say(f"\nScore: right +1, abstain 0, wrong -{exp6.PENALTY:g}, search -{exp6.SEARCH_COST:g}. Nothing was tuned on these questions.")
    json.dump([dict(question=test.Q[i], gold=test.gold[i], evidence=c, action=["memory", "search", "abstain"][S[final][1][h * n + i]], memory=T[reader]["info"]["mem"][i]["answer"],
        searched=T[reader]["info"][c][i]["answer"]) for h, c in enumerate(HALVES) for i in range(n)], open(f"{out}/final_rows{'_rehearse' if rehearse else ''}.json", "w"), indent=1)
    open(f"{out}/REPORT_final{'_rehearse' if rehearse else ''}.md", "w").write("\n".join(L) + "\n"); return lock, D, T, S

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_v2"); ap.add_argument("--rehearse", action="store_true"); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--adapter")
    a = ap.parse_args(); main(a.out, a.rehearse, a.bs, a.adapter)
