"""Smart-RAG v2, Steps 0-2: reproduce, model sweep, yes/no fix. Dev split only."""
import argparse, copy, gc, hashlib, json, math, os, random, re, string, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np

DEV = (400, 1400)            # validation[400:1400]; test = [1400:2400] is refused in load_data
TAU_DIRECT, TAU_ABSTAIN = 0.80, 0.45      # original Smart RAG thresholds (config.py)
EMBED = "sentence-transformers/all-MiniLM-L6-v2"
MODELS = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
          "3B": "Qwen/Qwen2.5-3B-Instruct"}

# ---------------------------------------------------------------- metrics
def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())

def em(p, g): return float(normalize(p) == normalize(g))

def f1(p, g):
    p, g = normalize(p).split(), normalize(g).split()
    n = sum((Counter(p) & Counter(g)).values())
    return 0.0 if n == 0 else 2 * n / (len(p) + len(g))

def correct(p, g):
    """The repo's lenient metric, unchanged, so numbers stay comparable with earlier runs."""
    return bool(em(p, g) == 1 or normalize(g) in normalize(p) or f1(p, g) >= 0.5)

def correct_strict(p, g):
    """Same, but the gold answer must match whole words, and yes/no must be the first word."""
    if normalize(g) in ("yes", "no"):
        return (normalize(p).split() or [""])[0] == normalize(g)
    return bool(em(p, g) == 1 or f" {normalize(g)} " in f" {normalize(p)} " or f1(p, g) >= 0.5)

# ---------------------------------------------------------------- statistics
def boot_ci(diff, n_boot=10000, seed=0):
    d = np.asarray(diff, float); rng = np.random.default_rng(seed)
    m = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(n_boot // 500)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def mcnemar(a, b):
    """Exact two-sided McNemar p-value for paired booleans."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    x, y = int((a & ~b).sum()), int((~a & b).sum()); n = x + y
    if n == 0: return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
            for k in range(min(x, y) + 1)]
    return min(1.0, 2 * sum(math.exp(v) for v in logs))

def paired(new, old):
    new, old = np.asarray(new, float), np.asarray(old, float); lo, hi = boot_ci(new - old)
    return dict(new=new.mean(), old=old.mean(), diff=(new - old).mean(), lo=lo, hi=hi, p=mcnemar(new, old))

def auroc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or not y.any(): return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((rank[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))

# ---------------------------------------------------------------- data
def load_data(lo, hi, ds=None):
    assert hi <= 1400, "validation[1400:2400] is the held-out test set: Step 8 only"
    if ds is None:
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[{lo}:{hi}]")
    qs, corpus, index = [], [], {}
    for ex in ds:
        local, gold = [], []
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            t = f"{title}: {' '.join(s.strip() for s in sents)}"
            if t not in index: index[t] = len(corpus); corpus.append(t)
            local.append(index[t])
            if title in set(ex["supporting_facts"]["title"]): gold.append(index[t])
        qs.append(dict(id=ex["id"], question=ex["question"], answer=ex["answer"], type=ex["type"],
                       local=local, gold=gold))
    return qs, corpus

AUX = r"(is|are|was|were|do|does|did|has|have|had|can|could|will|would|am)\b"
def is_yesno(q):
    """Yes/no detector that sees only the question (never the gold answer)."""
    q = q.strip().lower()
    if re.search(r"\bor\b", q): return False
    if re.match(AUX, q): return True
    return not re.search(r"\b(which|what|who|whom|whose|where|when|how|why)\b", q) \
        and bool(re.search(r",\s*" + AUX + r"[^,]*\?*$", q))

# ---------------------------------------------------------------- retrieval
class Retrieval:
    def __init__(self, corpus, encode=None):
        if encode is None:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(EMBED)
            encode = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        self.encode, self.corpus, self.emb = encode, corpus, np.asarray(encode(corpus))
        toks = [self.tok(t) for t in corpus]; self.dl = np.array([len(t) for t in toks], float)
        self.post = {}
        for i, t in enumerate(toks):
            for w, c in Counter(t).items(): self.post.setdefault(w, []).append((i, c))

    @staticmethod
    def tok(s): return re.findall(r"\w+", s.lower())

    def bm25(self, q, k1=1.5, b=0.75):
        s, N = np.zeros(len(self.corpus)), len(self.corpus)
        for w in set(self.tok(q)):
            p = self.post.get(w)
            if not p: continue
            i = np.array([x[0] for x in p]); c = np.array([x[1] for x in p], float)
            s[i] += math.log(1 + (N - len(p) + .5) / (len(p) + .5)) * c * (k1 + 1) / \
                (c + k1 * (1 - b + b * self.dl[i] / self.dl.mean()))
        return s

    def top(self, qs, k=4, hybrid=False, pooled=True, w=(3, 1), c=60):
        E, out = np.asarray(self.encode([q["question"] for q in qs])), []
        for q, e in zip(qs, E):
            cand = np.arange(len(self.corpus)) if pooled else np.array(q["local"])
            rank = lambda s: np.argsort(np.argsort(-s, kind="stable"), kind="stable")
            d = self.emb[cand] @ e
            s = w[0] / (c + 1 + rank(d)) + w[1] / (c + 1 + rank(self.bm25(q["question"])[cand])) if hybrid else d
            out.append([int(cand[i]) for i in np.argsort(-s, kind="stable")[:k]])
        return out

    def support(self, answers, hits):
        A = np.asarray(self.encode(answers))
        return [float((self.emb[h] @ a).max()) if s.strip() else 0.0 for a, h, s in zip(A, hits, answers)]

def both_gold(qs, hits): return float(np.mean([set(q["gold"]) <= set(h) for q, h in zip(qs, hits)]))

def halve_on_oom(torch, fn, idx):
    """Run fn on a batch. If the GPU runs out of memory, run the two halves instead."""
    full = False
    try: fn(idx)
    except torch.cuda.OutOfMemoryError:
        if len(idx) == 1: raise
        full = True
    if full:                                              # outside except, so the failed attempt is freed first
        gc.collect(); torch.cuda.empty_cache(); m = len(idx) // 2; print(f"[memory] splitting a batch of {len(idx)}", flush=True)
        halve_on_oom(torch, fn, idx[:m]); halve_on_oom(torch, fn, idx[m:])

# ---------------------------------------------------------------- generation (prompts identical to generator.py)
class LM:
    def __init__(self, name, dtype="float32", model=None, tok=None):
        import torch
        self.torch = torch
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name)
        self.tok, self.name, self.dtype = tok, name, dtype
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(getattr(torch, dtype)).to(self.dev).eval(); tok.padding_side = "left"
        if tok.pad_token_id is None: tok.pad_token = tok.eos_token
        self.default_penalty = float(self.model.generation_config.repetition_penalty or 1.0)

    replicas = ()

    def replicate(self, devices=None):
        """Copies of the model on the other GPUs. generate() shares its batches between them."""
        if devices is None: devices = [f"cuda:{i}" for i in range(1, self.torch.cuda.device_count())]
        self.replicas = [copy.deepcopy(self.model).to(d).eval() for d in devices]; gc.collect()
        if self.torch.cuda.is_available(): self.torch.cuda.empty_cache()

    def prompt(self, q, ctx=None):
        if ctx:
            s = ("Answer the question using ONLY the context. "
                 "Reply with a short phrase (a few words), no explanation.")
            u = f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer:"
        else:
            s = "Answer the question from your own knowledge. Reply with a short phrase (a few words), no explanation."
            u = f"Question: {q}\nAnswer:"
        return self.tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                            tokenize=False, add_generation_prompt=True)

    def _batches(self, prompts, bs):
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            yield idx, self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(self.dev)

    def generate(self, prompts, penalty, bs=16, max_new=24):
        """Greedy decoding. Keeps one log-probability per token instead of the full vocabulary scores, so long outputs fit."""
        torch, out = self.torch, [None] * len(prompts)
        special = {self.tok.eos_token_id, self.tok.pad_token_id}

        lock, done, t0 = threading.Lock(), [0, time.time()], time.time()

        def run(idx, model):
            with lock: x = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True)
            x, lp = x.to(next(model.parameters()).device), []
            def keep(_, scores):                          # runs after the repetition penalty; greedy picks the maximum
                lp.append(scores.max(-1).values.float() - torch.logsumexp(scores.float(), -1)); return scores
            seq = model.generate(**x, max_new_tokens=max_new, do_sample=False, repetition_penalty=penalty,
                                 logits_processor=[keep], pad_token_id=self.tok.pad_token_id)
            ids, P = seq[:, x["input_ids"].shape[1]:].cpu(), torch.stack(lp, 1).cpu()
            for r, j in enumerate(idx):
                v = [float(a) for a, t in zip(P[r], ids[r].tolist()) if t not in special]
                assert all(math.isfinite(a) for a in v), f"non-finite scores from {self.name} in {self.dtype}"
                out[j] = dict(answer=self.tok.decode(ids[r], skip_special_tokens=True).strip(),
                              conf=math.exp(sum(v) / len(v)) if v else 0.0)

        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        todo = [order[i:i + bs] for i in range(0, len(order), bs)][::-1]

        def work(model):
            with torch.no_grad():
                while True:
                    with lock:
                        if not todo: return
                        idx = todo.pop()
                    halve_on_oom(torch, lambda part: run(part, model), idx)
                    with lock:
                        done[0] += len(idx)
                        if time.time() - done[1] > 120:
                            done[1] = time.time(); print(f"    {done[0]}/{len(prompts)} after {(time.time() - t0) / 60:.0f} min", flush=True)
        if not self.replicas: work(self.model)
        else:
            with ThreadPoolExecutor(1 + len(self.replicas)) as pool:
                for f in [pool.submit(work, m) for m in (self.model, *self.replicas)]: f.result()
        return out

    def yesno(self, prompts, bs=16):
        """P(yes) from the first answer token, over the yes and no spellings only."""
        torch, out = self.torch, [None] * len(prompts)
        first = lambda ws: sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in ws})
        Y, N = first(["Yes", "yes"]), first(["No", "no"]); assert not set(Y) & set(N)
        with torch.no_grad():
            for idx, x in self._batches(prompts, bs):
                pos = (x["attention_mask"].cumsum(-1) - 1).clamp(min=0)
                h = self.model(**x, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
                z = torch.logsumexp(h[:, Y], -1) - torch.logsumexp(h[:, N], -1)
                for r, j in enumerate(idx): out[j] = float(torch.sigmoid(z[r]))
        return out

# ---------------------------------------------------------------- cache
def cached(out, key, payload, fn):
    """Reuse a finished arm only if its exact inputs match."""
    h = hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]; p = f"{out}/arm_{key}.json"
    if os.path.exists(p):
        d = json.load(open(p))
        if d["hash"] == h: print(f"[cached] {key}"); return d["rows"]
    t = time.time(); rows = fn(); dt = time.time() - t
    json.dump(dict(hash=h, seconds=dt, rows=rows), open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    print(f"[{dt:6.0f}s] {key}", flush=True); return rows

# ---------------------------------------------------------------- analysis helpers
def cv_threshold(conf, mem, ret, mode="coverage", folds=5, slack=0.01, seed=0):
    """Choose a memory threshold on 4 folds, apply it to the 5th. mode="coverage": lowest threshold within
    `slack` of retrieve-all (the plan's rule). mode="accuracy": the most accurate threshold."""
    conf, mem, ret = np.asarray(conf), np.asarray(mem, float), np.asarray(ret, float)
    fold = np.random.default_rng(seed).permutation(len(conf)) % folds; use = np.zeros(len(conf), bool)
    for f in range(folds):
        tr = fold != f; ts = np.r_[np.unique(np.quantile(conf[tr], np.linspace(0, 1, 101))), np.inf]
        acc = np.array([np.where(conf[tr] >= t, mem[tr], ret[tr]).mean() for t in ts])
        best = ts[np.argmax(acc >= ret[tr].mean() - slack)] if mode == "coverage" else ts[len(ts) - 1 - np.argmax(acc[::-1])]
        use[~tr] = conf[~tr] >= best
    return use, np.where(use, mem, ret)

def cv_yes_bias(p, gold_yes, folds=5, seed=0):
    """Cross-fitted decision threshold on P(yes); fixes a yes-leaning model without peeking."""
    p, y = np.asarray(p), np.asarray(gold_yes, bool)
    fold = np.random.default_rng(seed).permutation(len(p)) % folds; pred = np.zeros(len(p), bool)
    for f in range(folds):
        tr = fold != f; ts = np.unique(np.r_[0.5, p[tr]])
        pred[~tr] = p[~tr] >= max(ts, key=lambda t: (((p[tr] >= t) == y[tr]).mean(), -abs(t - .5)))
    return pred

def pr(d): return (f"{d['new']:.3f} vs {d['old']:.3f}: {100*d['diff']:+.1f} pts "
                   f"[{100*d['lo']:+.1f}, {100*d['hi']:+.1f}], McNemar p={d['p']:.2g}")

# ---------------------------------------------------------------- main
def main(out="results_v2", n=None, models=tuple(MODELS), bs=16, ds=None, encode=None, make_lm=None):
    os.makedirs(out, exist_ok=True); random.seed(0); np.random.seed(0)
    lo, hi = DEV; hi = lo + n if n else hi
    qs, corpus = load_data(lo, hi, ds); gold = [q["answer"] for q in qs]; R = Retrieval(corpus, encode)
    L = [f"# Smart-RAG v2: Steps 0-2 on validation[{lo}:{hi}]", "",
         f"{len(qs)} questions, {len(corpus)} pooled passages. Lenient accuracy is the repo's metric; "
         "strict needs whole-word matches.", ""]
    say = lambda s="": (L.append(s), print(s, flush=True))

    say("## Retrieval (both-gold@4)"); say("| Retriever | Pooled corpus | Own 10 paragraphs |"); say("|---|---|---|")
    H = {(h, p): R.top(qs, hybrid=h, pooled=p) for h in (False, True) for p in (True, False)}
    bg = {k: both_gold(qs, v) for k, v in H.items()}
    say(f"| MiniLM | {bg[False, True]:.3f} | {bg[False, False]:.3f} |")
    say(f"| MiniLM + BM25 3:1 RRF | {bg[True, True]:.3f} | {bg[True, False]:.3f} |")
    pooled = abs(bg[True, True] - .49) <= abs(bg[True, False] - .49)
    say(f"\nEarlier report: 0.490. Closest hybrid setting: **{'pooled' if pooled else 'own 10 paragraphs'}**, "
        "used as the top-4 context below.\n")
    hyb, dense = H[True, pooled], H[False, True]
    ctx = lambda ids: "\n\n".join(f"[{i+1}] {corpus[j]}" for i, j in enumerate(ids))
    make_lm = make_lm or (lambda m: LM(MODELS[m], "float32" if m == "0.5B" else "float16"))
    ok = lambda rows, m=correct: np.array([m(r["answer"], g) for r, g in zip(rows, gold)])
    A, P = {}, {}
    yidx = [i for i, q in enumerate(qs) if is_yesno(q["question"])]

    for m in models:
        lm = make_lm(m); pen = lm.default_penalty; say(f"<!-- {m}: shipped repetition_penalty={pen} -->")
        pro = {"closed": [lm.prompt(q["question"]) for q in qs],
               "top4": [lm.prompt(q["question"], ctx(h)) for q, h in zip(qs, hyb)],
               "oracle": [lm.prompt(q["question"], ctx(q["gold"])) for q in qs]}
        arms = [(c, 1.0) for c in pro]
        if m == models[0]:
            pro["dense4"] = [lm.prompt(q["question"], ctx(h)) for q, h in zip(qs, dense)]
            arms += [(c, pen) for c in ("closed", "dense4", "top4")]
        for c, pn in arms:
            A[m, c, pn] = cached(out, f"{m}_{c}_pen{pn}", [lm.name, lm.dtype, pn, pro[c]],
                                 lambda: lm.generate(pro[c], pn, bs))
        for c in ("closed", "top4", "oracle"):
            sub = [pro[c][i] for i in yidx]
            P[m, c] = cached(out, f"{m}_{c}_yesno", [lm.name, lm.dtype, "yn", sub], lambda: lm.yesno(sub, bs))
        base_pen = pen if m == models[0] else base_pen
        lm.model = None; gc.collect()
        if lm.torch.cuda.is_available(): lm.torch.cuda.empty_cache()

    m0 = models[0]; cl, de, hy = (A[m0, c, base_pen] for c in ("closed", "dense4", "top4"))
    say("## Step 0: reproduce"); say("| System | Accuracy | Strict | Reported |"); say("|---|---|---|---|")
    fin = [.5 * r["conf"] + .5 * s for r, s in zip(de, R.support([r["answer"] for r in de], dense))]
    direct = np.array([r["conf"] >= TAU_DIRECT for r in cl]); abst = ~direct & (np.array(fin) < TAU_ABSTAIN)
    def smart(met, forced): return np.where(direct, ok(cl, met), ok(de, met) & (forced | ~abst))
    say(f"| Baseline RAG (MiniLM top-4) | {ok(de).mean():.3f} | {ok(de, correct_strict).mean():.3f} | 0.328 |")
    say(f"| Original Smart-RAG | {smart(correct, False).mean():.3f} | {smart(correct_strict, False).mean():.3f} | 0.284 |")
    say(f"| Original Smart-RAG, never abstains | {smart(correct, True).mean():.3f} | {smart(correct_strict, True).mean():.3f} | new |")
    say(f"| Hybrid top-4, retrieve-all | {ok(hy).mean():.3f} | {ok(hy, correct_strict).mean():.3f} | not reported |")
    say("| Improved router | needs the unpushed `improved/` code | | 0.308 |")
    say(f"\nOriginal Smart-RAG: {direct.mean():.1%} from memory, {abst.mean():.1%} abstained.\n")

    say(f"## Step 0b: repetition penalty ({m0}, shipped value {base_pen} vs off)")
    if base_pen == 1.0: say("The shipped value is already 1.0, so there is nothing to change.")
    else:
        for c in ("closed", "top4"): say(f"- {c}: {pr(paired(ok(A[m0, c, 1.0]), ok(A[m0, c, base_pen])))}")
    say()

    say("## Step 1: model sweep (penalty off)")
    say("| Model | Closed-book | Top-4 | Oracle gold | Oracle strict | Closed-book vs " + m0 + " | Gate (+5) |"); say("|---|---|---|---|---|---|---|")
    passed = []
    for m in models:
        a = {c: ok(A[m, c, 1.0]) for c in ("closed", "top4", "oracle")}; txt = gate = "-"
        if m != m0:
            d = paired(a["closed"], ok(A[m0, "closed", 1.0])); txt = pr(d).split(": ", 1)[1]
            gate = "pass" if d["diff"] >= .05 and d["lo"] > 0 else "fail"
            if gate == "pass": passed.append(m)
        say(f"| {m} | {a['closed'].mean():.3f} | {a['top4'].mean():.3f} | {a['oracle'].mean():.3f} | "
            f"{ok(A[m, 'oracle', 1.0], correct_strict).mean():.3f} | {txt} | {gate} |")
    say(f"\nSmallest model through the gate: **{passed[0] if passed else 'none'}**. "
        "Oracle gold is the most that better retrieval alone can deliver for a model.\n")

    say("## Step 2: yes/no fix"); isyn = np.array([normalize(g) in ("yes", "no") for g in gold]); det = np.zeros(len(qs), bool); det[yidx] = True
    say(f"Question-only detector: {det.sum()} flagged, precision {(det & isyn).sum()/max(det.sum(),1):.3f}, recall {(det & isyn).sum()/max(isyn.sum(),1):.3f}. {isyn.sum()} real yes/no questions, so this step moves overall accuracy by at most {isyn.mean():.1%}.\n")
    say("| Model | Context | Yes/no: free text | Yes/no: constrained | Constrained, bias-corrected (CV) | Says yes | Overall change |"); say("|---|---|---|---|---|---|---|")
    fixed = {}
    for m in models:
        for c in ("closed", "top4", "oracle"):
            free, rows = A[m, c, 1.0], [dict(r) for r in A[m, c, 1.0]]; p = np.array(P[m, c], float)
            for i, v in zip(yidx, p): rows[i] = dict(answer="yes" if v >= .5 else "no", conf=float(max(v, 1 - v)))
            fixed[m, c] = rows; s, s0 = ok(rows, correct_strict), ok(free, correct_strict)
            k = [j for j, i in enumerate(yidx) if isyn[i]]; gy = np.array([normalize(gold[yidx[j]]) == "yes" for j in k], bool)
            cal = (cv_yes_bias(p[k], gy) == gy).mean() if len(k) >= 10 else float("nan")
            sel = det & isyn
            say(f"| {m} | {c} | {s0[sel].mean():.3f} | {s[sel].mean():.3f} | {cal:.3f} | {(p >= .5).mean():.0%} | {pr(paired(s, s0)).split(': ',1)[1]} |")
    say("\nThis table uses the strict metric. Always answering one word scores about 50-55% on yes/no questions, so compare against that.\n")

    say("## Memory routing preview (raw confidence, after Step 2)")
    say("| Model | Closed-book AUROC | Retrieve-all | Max memory within 1 pt: accuracy (memory share) | Max accuracy: accuracy (memory share) | Best possible routing |"); say("|---|---|---|---|---|---|")
    for m in models:
        c, t = ok(fixed[m, "closed"]), ok(fixed[m, "top4"]); cf = [r["conf"] for r in fixed[m, "closed"]]
        (u1, r1), (u2, r2) = cv_threshold(cf, c, t), cv_threshold(cf, c, t, "accuracy")
        say(f"| {m} | {auroc(cf, c):.3f} | {t.mean():.3f} | {r1.mean():.3f} ({u1.mean():.0%}) | {r2.mean():.3f} ({u2.mean():.0%}) | {(c | t).mean():.3f} |")
    say("\n'Best possible routing' counts a question as right if either route is right: no router can beat it with these two routes. Thresholds are chosen by 5-fold CV.")
    json.dump([dict(q, both_gold=set(q["gold"]) <= set(h), hits=h) for q, h in zip(qs, hyb)], open(f"{out}/questions.json", "w"))
    open(f"{out}/REPORT.md", "w").write("\n".join(L) + "\n"); return A, P

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_v2"); ap.add_argument("--n", type=int)
    ap.add_argument("--models", nargs="+", default=list(MODELS)); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args(); main(a.out, a.n, tuple(a.models), a.bs)
