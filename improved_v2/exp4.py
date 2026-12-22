"""Smart-RAG v2, Step 3b: combine the two best retrievers, then test the reader (reasoning, 7B). Dev split only."""
import argparse, gc, json, os, re
import numpy as np
import exp, exp3
from exp3 import best, uniq, score

M7 = "Qwen/Qwen2.5-7B-Instruct"

def load_lm(m):
    if m != "7B": return exp.LM(exp.MODELS[m], "float16")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    assert torch.cuda.device_count() >= 2, "7B needs both GPUs: set Accelerator to GPU T4 x2"
    lm = exp.LM.__new__(exp.LM); lm.torch, lm.name, lm.dtype, lm.dev = torch, M7, "float16", "cuda:0"
    lm.tok = AutoTokenizer.from_pretrained(M7); lm.tok.padding_side = "left"
    lm.model = AutoModelForCausalLM.from_pretrained(M7, torch_dtype=torch.float16, device_map="balanced").eval()
    return lm

def reason_prompt(lm, q, ctx):
    s = ("Answer the question using ONLY the context. First write one or two short sentences linking the facts you need. "
         "Then finish with a new line in the form 'Answer: ' followed by a short phrase (a few words). "
         "For a yes/no question the phrase must be yes or no.")
    return lm.tok.apply_chat_template([{"role": "system", "content": s},
        {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}], tokenize=False, add_generation_prompt=True)

def final_answer(t):
    """Text after the last 'Answer:'. No marker counts as unparsed, and the last line is used."""
    m = re.findall(r"answer\s*:\s*\**\s*([^\n]*)", t, flags=re.I)
    if m and m[-1].strip(" *"): return m[-1].strip(" *"), True
    lines = [x for x in t.split("\n") if x.strip()]
    return (lines[-1].strip() if lines else ""), False

def main(out="results_v2", n=None, models=("3B", "7B"), bs=16, ds=None, encode=None, make_lm=None, ce=None):
    os.makedirs(out, exist_ok=True); lo, hi = exp.DEV; hi = lo + n if n else hi; make_lm = make_lm or load_lm
    qs, corpus = exp.load_data(lo, hi, ds); gold = [q["answer"] for q in qs]
    R = exp.Retrieval(corpus, encode); ce = ce or exp3.Reranker(); T = exp3.Titles([c.split(": ", 1)[0] for c in corpus])
    links = lambda ids: [x for a in ids for x in T.find(corpus[a].split(": ", 1)[1])]
    sc = lambda queries, pools: score(ce, [[(q, i, corpus[i]) for i in p] for q, p in zip(queries, pools)])
    L = [f"# Smart-RAG v2: Step 3b (reader) on validation[{lo}:{hi}]", ""]; say = lambda s="": (L.append(s), print(s, flush=True))
    Q = [q["question"] for q in qs]

    # ---- retrieval: Step 3's winner, then the same with title links added
    h20 = R.top(qs, k=20, hybrid=True); s1 = sc(Q, h20); named = [T.find(q) for q in Q]
    pool = [uniq(p + m + links(uniq(m[:4] + best(s, 3)))) for p, m, s in zip(h20, named, s1)]; s1L = sc(Q, pool)
    m0 = models[0]; lm = make_lm(m0)
    fp = [exp3.followup_prompt(lm, q, corpus[best(s, 1)[0]]) for q, s in zip(Q, s1)]
    fq = [r["answer"].split("\n")[0].strip() or q for q, r in zip(Q, exp.cached(out, f"{m0}_followup", [lm.name, lm.dtype, fp],
                                                                               lambda: lm.generate(fp, 1.0, bs, 32)))]
    h2 = R.top([dict(q, question=f) for q, f in zip(qs, fq)], k=10, hybrid=True); s2 = sc(fq, h2)
    big = [uniq(p + h + T.find(f) + links(best(s, 2))) for p, h, f, s in zip(pool, h2, fq, s2)]
    s2L, sJ = sc(fq, big), sc([q + " " + f for q, f in zip(Q, fq)], big)
    alt = lambda a, b, k=8: uniq([x for p in zip(a, b) for x in p] + a + b)[:k]
    def fuse(*ranks):
        s = {}
        for r in ranks:
            for j, i in enumerate(r): s[i] = s.get(i, 0) + 1 / (10 + j)
        return best(s, 8)
    A0, A1, A2, A3 = "follow-up (Step 3)", "follow-up + links, alternate", "follow-up + links, one joint query", "follow-up + links, fused"
    V = {A0: [alt(best(a, 8), best(b, 8)) for a, b in zip(s1, s2)],
         A1: [alt(best(a, 8), best(b, 8)) for a, b in zip(s1L, s2L)],
         A2: [best(s, 8) for s in sJ],
         A3: [fuse(best(a, 20), best(b, 20), best(c, 20)) for a, b, c in zip(s1L, s2L, sJ)]}
    hit = lambda v, k=4: np.array([set(q["gold"]) <= set(h[:k]) for q, h in zip(qs, V[v])])
    br = np.array([q["type"] == "bridge" for q in qs]); mean = lambda x: float(np.mean(x)) if len(x) else float("nan")
    say("## Retrieval"); say("| Retriever | Both gold @4 | Both gold @8 | Bridge @4 | Comparison @4 |"); say("|---|---|---|---|---|")
    for v in V: say(f"| {v} | {hit(v).mean():.3f} | {hit(v, 8).mean():.3f} | {mean(hit(v)[br]):.3f} | {mean(hit(v)[~br]):.3f} |")
    say(f"\nCandidates include both gold paragraphs for {np.mean([set(q['gold']) <= set(p) for q, p in zip(qs, big)]):.3f} of questions.")
    win = max(V, key=lambda v: hit(v).mean()); say(f"Used below: **{win}**, top-4.\n")

    # ---- reader: {3B, 7B} x {direct, reason first}, on the chosen top-4 and on the gold paragraphs
    ctx = lambda ids: "\n\n".join(f"[{i+1}] {corpus[j]}" for i, j in enumerate(ids))
    C = {"base": [ctx(h[:4]) for h in V[A0]], "top4": [ctx(h[:4]) for h in V[win]], "oracle": [ctx(q["gold"]) for q in qs]}
    G, parsed, B = {}, {}, {}; yidx = [i for i, q in enumerate(Q) if exp.is_yesno(q)]
    for m in models:
        if m != m0: lm = make_lm(m)
        b = bs if m != "7B" else max(1, bs // 2)
        for c in (("base",) if m == m0 else ()) + ("top4", "oracle"):
            p = [lm.prompt(q, x) for q, x in zip(Q, C[c])]
            G[m, c, "direct"] = exp.cached(out, f"{m}_s3b_{c}_direct", [lm.name, lm.dtype, p], lambda: lm.generate(p, 1.0, b))
            if c == "base": continue
            p2 = [reason_prompt(lm, q, x) for q, x in zip(Q, C[c])]
            raw = exp.cached(out, f"{m}_s3b_{c}_reason", [lm.name, lm.dtype, 200, p2], lambda: lm.generate(p2, 1.0, b, 200))
            f = [final_answer(r["answer"]) for r in raw]; parsed[m, c] = np.mean([x[1] for x in f])
            G[m, c, "reason"] = [dict(r, answer=x[0]) for r, x in zip(raw, f)]
        sub = [lm.prompt(Q[i], C["top4"][i]) for i in yidx]
        B[m] = exp.cached(out, f"{m}_s3b_yesno", [lm.name, lm.dtype, sub], lambda: lm.yesno(sub, b))
        lm.model = None; gc.collect()
        if lm.torch.cuda.is_available(): lm.torch.cuda.empty_cache()

    ok = lambda k, f=exp.correct: np.array([f(r["answer"], g) for r, g in zip(G[k], gold)])
    say("## Accuracy"); say("| Model | Paragraphs | Style | Accuracy | Strict | Exact match | Bridge | Comparison | Words per answer | Change vs Step 3 |"); say("|---|---|---|---|---|---|---|---|---|---|")
    ref = ok((m0, "base", "direct")); name = {"base": "Step 3 top-4", "top4": "chosen top-4", "oracle": "gold only"}
    for k in G:
        a = ok(k); d = "-" if k[1] != "top4" else exp.pr(exp.paired(a, ref)).split(": ", 1)[1]
        say(f"| {k[0]} | {name[k[1]]} | {k[2]} | {a.mean():.3f} | {ok(k, exp.correct_strict).mean():.3f} | {ok(k, exp.em).mean():.3f} | {mean(a[br]):.3f} | "
            f"{mean(a[~br]):.3f} | {np.mean([len(r['answer'].split()) for r in G[k]]):.1f} | {d} |")
    say("\nReasoned answers that followed the format: " + ", ".join(f"{m} {name[c]} {v:.1%}" for (m, c), v in parsed.items()) + ".\n")

    say("## One change at a time (chosen top-4)"); pairs = [("Better retrieval", (m0, "top4", "direct"), (m0, "base", "direct"))]
    for m in models: pairs.append((f"{m}: reason first", (m, "top4", "reason"), (m, "top4", "direct")))
    if len(models) > 1:
        for s in ("direct", "reason"): pairs.append((f"{models[1]} instead of {m0}, {s}", (models[1], "top4", s), (m0, "top4", s)))
    for t, a, b in pairs: say(f"- {t}: {exp.pr(exp.paired(ok(a), ok(b)))}")

    say("\n## Yes/no questions (chosen top-4, strict)"); say("| Model | Direct | Reason first | Bias-corrected (CV) |"); say("|---|---|---|---|")
    k = [j for j, i in enumerate(yidx) if exp.normalize(gold[i]) in ("yes", "no")]; ids = [yidx[j] for j in k]
    gy = np.array([exp.normalize(gold[i]) == "yes" for i in ids], bool)
    for m in models:
        c = (exp.cv_yes_bias(np.array(B[m])[k], gy) == gy).mean() if len(k) >= 10 else float("nan")
        say(f"| {m} | {mean(ok((m, 'top4', 'direct'), exp.correct_strict)[ids]):.3f} | {mean(ok((m, 'top4', 'reason'), exp.correct_strict)[ids]):.3f} | {c:.3f} |")
    say(f"\nOnly {len(k)} questions, so differences under about 12 points are noise.\n")

    top = max((x for x in G if x[1] == "top4"), key=lambda x: ok(x).mean()); a, h = ok(top), hit(win)
    say("## Where the errors are"); say(f"Best: **{top[0]}, {top[2]}**, {a.mean():.3f}, 95% CI [{exp.boot_ci(a)[0]:.3f}, {exp.boot_ci(a)[1]:.3f}].")
    say(f"Both gold paragraphs present: {h.mean():.3f} of questions, accuracy {mean(a[h]):.3f}. At least one missing: accuracy {mean(a[~h]):.3f}.")
    say("The best setup was picked on dev, so expect the held-out score to be a little lower.")
    json.dump([dict(id=q["id"], question=q["question"], gold=g, followup=f, hits=V[win][i][:8], gold_ids=q["gold"],
                    answers={"|".join(x): G[x][i]["answer"] for x in G}) for i, (q, g, f) in enumerate(zip(qs, gold, fq))],
              open(f"{out}/step3b_rows.json", "w"), indent=1)
    open(f"{out}/REPORT_step3b.md", "w").write("\n".join(L) + "\n"); return V, G

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_v2"); ap.add_argument("--n", type=int)
    ap.add_argument("--models", nargs="+", default=["3B", "7B"]); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args(); main(a.out, a.n, tuple(a.models), a.bs)
