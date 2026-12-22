"""Smart-RAG v2, Step 3: retrieval. Reranking, title links, two-hop scoring, LLM follow-up query. Dev split only."""
import argparse, gc, json, os, re
import numpy as np
import exp

RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class Reranker:
    """Raw cross-encoder logits, longest pairs first."""
    def __init__(self, name=RERANKER):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModelForSequenceClassification.from_pretrained(name).float().to(self.dev).eval()

    def __call__(self, pairs, bs=256):
        out = np.zeros(len(pairs)); order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][0]) - len(pairs[i][1]))
        with self.torch.no_grad():
            for i in range(0, len(order), bs):
                j = order[i:i + bs]
                x = self.tok([pairs[a][0] for a in j], [pairs[a][1] for a in j], truncation="longest_first",
                             max_length=384, padding=True, return_tensors="pt").to(self.dev)
                out[j] = self.m(**x).logits[:, 0].float().cpu().numpy()
        return out

class Titles:
    """Finds corpus passages whose title is mentioned in a text. Uses titles only, never gold labels."""
    def __init__(self, titles):
        self.ix = {}
        for i, t in enumerate(titles):
            k = tuple(exp.Retrieval.tok(re.sub(r"\s*\([^)]*\)\s*$", "", t)))
            if k and (len(k) > 1 or len(k[0]) >= 5): self.ix.setdefault(k, []).append(i)
        self.n = min(max(map(len, self.ix), default=0), 10)

    def find(self, text, cap=15):
        w, out, i = exp.Retrieval.tok(text), [], 0
        while i < len(w):
            for n in range(min(self.n, len(w) - i), 0, -1):       # longest title first
                hit = self.ix.get(tuple(w[i:i + n]))
                if hit: out += [h for h in hit if h not in out]; i += n - 1; break
            i += 1
        return out[:cap]

def score(ce, jobs):
    """jobs: per question, a list of (query, passage id, text). Returns {id: score} per question."""
    flat = ce([(q, t) for J in jobs for q, _, t in J]); out, k = [], 0
    for J in jobs: out.append({i: float(flat[k + a]) for a, (_, i, _) in enumerate(J)}); k += len(J)
    return out

best = lambda s, k: sorted(s, key=lambda i: -s[i])[:k]
uniq = lambda x: list(dict.fromkeys(x))

def two_hop(ce, qs, corpus, pool, s1, k=8, beam=3, words=80):
    """Score passage B given the question plus passage A; rank pairs by s1(A) + s2(B | A)."""
    firsts = [best(s, beam) for s in s1]; P = [[] for _ in qs]
    for b in range(beam):
        jobs = [[(q["question"] + " " + " ".join(corpus[f[b]].split()[:words]), i, corpus[i]) for i in p if i != f[b]]
                if b < len(f) else [] for q, p, f in zip(qs, pool, firsts)]
        for r, (s, f) in enumerate(zip(score(ce, jobs), firsts)):
            if b < len(f): P[r] += [(s1[r][f[b]] + v, f[b], i) for i, v in s.items()]
    return [uniq([x for _, a, b in sorted(p, key=lambda z: -z[0]) for x in (a, b)] + best(s, k))[:k] for p, s in zip(P, s1)]

def followup_prompt(lm, q, para):
    s = ("You write search queries. Given a question and one paragraph that may answer part of it, write one short "
         "search query for the information that is still missing. Name the person, place or work to look up. "
         "Reply with the query only.")
    return lm.tok.apply_chat_template([{"role": "system", "content": s},
        {"role": "user", "content": f"Paragraph:\n{para}\n\nQuestion: {q}\nSearch query:"}], tokenize=False, add_generation_prompt=True)

def main(out="results_v2", n=None, model="3B", bs=16, ds=None, encode=None, make_lm=None, ce=None):
    os.makedirs(out, exist_ok=True); lo, hi = exp.DEV; hi = lo + n if n else hi
    qs, corpus = exp.load_data(lo, hi, ds); gold = [q["answer"] for q in qs]
    R = exp.Retrieval(corpus, encode); ce = ce or Reranker()
    T = Titles([c.split(": ", 1)[0] for c in corpus])
    L = [f"# Smart-RAG v2: Step 3 (retrieval) on validation[{lo}:{hi}], {model}", "", f"{len(qs)} questions, {len(corpus)} pooled passages.", ""]
    say = lambda s="": (L.append(s), print(s, flush=True))

    # ---- candidates and rankings (8 deep, so top-4 and top-8 come from the same ranking)
    h20 = R.top(qs, k=20, hybrid=True); V = {"hybrid (Step 1 baseline)": [h[:8] for h in h20]}
    s1 = score(ce, [[(q["question"], i, corpus[i]) for i in p] for q, p in zip(qs, h20)])
    V["+ rerank 20 to 4"] = [best(s, 8) for s in s1]
    V["+ two-hop scoring"] = two_hop(ce, qs, corpus, h20, s1)
    named = [T.find(q["question"]) for q in qs]          # passages the question names directly
    pool = [uniq(p + m + [x for a in uniq(m[:4] + best(s, 3)) for x in T.find(corpus[a].split(": ", 1)[1])])
            for p, m, s in zip(h20, named, s1)]
    s1L = score(ce, [[(q["question"], i, corpus[i]) for i in p] for q, p in zip(qs, pool)])
    V["+ title links, rerank"] = [best(s, 8) for s in s1L]
    V["+ title links, two-hop scoring"] = two_hop(ce, qs, corpus, pool, s1L)

    lm = make_lm(model) if make_lm else exp.LM(exp.MODELS[model], "float16")
    fp = [followup_prompt(lm, q["question"], corpus[best(s, 1)[0]]) for q, s in zip(qs, s1)]
    fq = [r["answer"].split("\n")[0].strip() or q["question"] for q, r in
          zip(qs, exp.cached(out, f"{model}_followup", [lm.name, lm.dtype, fp], lambda: lm.generate(fp, 1.0, bs, 32)))]
    h2 = R.top([dict(q, question=f) for q, f in zip(qs, fq)], k=10, hybrid=True)
    s2 = score(ce, [[(f, i, corpus[i]) for i in p] for f, p in zip(fq, h2)])
    def alternate(a, b, k=8):
        r = [x for p in zip(a, b) for x in p]; return uniq(r + a + b)[:k]
    V["+ LLM follow-up query"] = [alternate(best(a, 8), best(b, 8)) for a, b in zip(s1, s2)]

    say("## Retrieval"); say("| Retriever | Both gold @4 | Both gold @8 | Bridge @4 | Comparison @4 | Gate (+5 @4) |"); say("|---|---|---|---|---|---|")
    hit = lambda v, k: np.array([set(q["gold"]) <= set(h[:k]) for q, h in zip(qs, v)])
    br = np.array([q["type"] == "bridge" for q in qs]); names = list(V); b0 = hit(V[names[0]], 4)
    mean = lambda x: x.mean() if len(x) else float("nan")
    for v in names:
        a = hit(V[v], 4); say(f"| {v} | {a.mean():.3f} | {hit(V[v], 8).mean():.3f} | {mean(a[br]):.3f} | {mean(a[~br]):.3f} | "
                              + ("-" if v == names[0] else "pass" if a.mean() - b0.mean() >= .05 else "fail") + " |")
    say(f"\nAll candidates include both gold paragraphs for {np.mean([set(q['gold']) <= set(p) for q, p in zip(qs, pool)]):.3f} "
        f"of questions with title links, {np.mean([set(q['gold']) <= set(p) for q, p in zip(qs, h20)]):.3f} without.\n")

    # ---- answers: baseline, rerank, best cheap variant, LLM variant; then top-8 for the best of them
    cheap = max(names[2:5], key=lambda v: hit(V[v], 4).mean()); run = [names[0], names[1], cheap, names[5]]
    ctx = lambda ids: "\n\n".join(f"[{i+1}] {corpus[j]}" for i, j in enumerate(ids)); G = {}
    def answer(v, k):
        p = [lm.prompt(q["question"], ctx(h[:k])) for q, h in zip(qs, V[v])]
        key = f"{model}_top4_pen1.0" if (v, k) == (names[0], 4) else f"{model}_s3_{re.sub(r'[^a-z0-9]+', '-', v.lower()).strip('-')}_k{k}"
        G[v, k] = exp.cached(out, key, [lm.name, lm.dtype, 1.0, p], lambda: lm.generate(p, 1.0, bs if k <= 4 else max(1, bs // 2)))
    for v in run: answer(v, 4)
    ok = lambda key, m=exp.correct: np.array([m(r["answer"], g) for r, g in zip(G[key], gold)])
    top = max(run, key=lambda v: ok((v, 4)).mean()); answer(top, 8)
    if top != names[0]: answer(names[0], 8)

    say("## Accuracy"); say("| Context | Accuracy | Strict | Bridge | Comparison | Change vs baseline |"); say("|---|---|---|---|---|---|"); base = ok((names[0], 4))
    for v, k in G:
        a = ok((v, k)); say(f"| {v}, top-{k} | {a.mean():.3f} | {ok((v, k), exp.correct_strict).mean():.3f} | {mean(a[br]):.3f} | {mean(a[~br]):.3f} | "
                            + ("-" if (v, k) == (names[0], 4) else exp.pr(exp.paired(a, base)).split(": ", 1)[1]) + " |")
    say("\n## Where the errors are"); say("| Context | Both gold present: share | accuracy | Missing at least one: accuracy |"); say("|---|---|---|---|")
    for v, k in G:
        a, h = ok((v, k)), hit(V[v], k); say(f"| {v}, top-{k} | {h.mean():.3f} | {mean(a[h]):.3f} | {mean(a[~h]):.3f} |")
    v, k = max(G, key=lambda x: ok(x).mean()); a, h = ok((v, k)), hit(V[v], k); x, y = mean(a[h]), mean(a[~h])
    say(f"\nBest: **{v}, top-{k}** at {a.mean():.3f}. " + (f"At these rates, 70% needs both gold paragraphs for {(.7 - y) / (x - y):.0%} of questions."
        if x > .7 > y else "At these rates, better retrieval alone cannot reach 70%."))
    say("The best variants were picked on dev, so expect the held-out score to be a little lower.")
    json.dump([dict(id=q["id"], followup=f, **{v: V[v][r] for v in names}) for r, (q, f) in enumerate(zip(qs, fq))], open(f"{out}/step3_hits.json", "w"))
    open(f"{out}/REPORT_step3.md", "w").write("\n".join(L) + "\n"); return V, G

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_v2"); ap.add_argument("--n", type=int)
    ap.add_argument("--model", default="3B"); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args(); main(a.out, a.n, a.model, a.bs)
