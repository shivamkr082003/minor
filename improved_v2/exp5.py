"""Smart-RAG v2, Memory: teach the model a fixed set of HotpotQA passages with LoRA, then test it without retrieval.

Training data is written from the passages alone. Dev questions and answers are never trained on: they are only used
to drop synthetic questions that happen to resemble them, and to score the result.
"""
import argparse, gc, glob, hashlib, json, math, os, random, re, shutil, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch.utils.checkpoint
import exp, exp3
from exp4 import final_answer

RANK, LR, MAXLEN = 64, 2e-4, 384
body = lambda p: p.split(": ", 1)[1]
title = lambda p: p.split(": ", 1)[0]
bare = lambda t: re.sub(r"\s*\([^)]*\)\s*$", "", t)
sents = lambda t: [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
has = lambda text, a: f" {exp.normalize(a)} " in f" {exp.normalize(text)} "

# ---------------------------------------------------------------- training data
FACTS = ("Write 6 different factual questions that the passage answers. Every question must name its subject in full, so it makes "
         "sense without the passage. Each answer is a short phrase copied from the passage. Format each as two lines:\nQ: question\nA: answer")
REVERSE = ("Write 3 different questions whose answer is exactly \"{t}\". Describe it using facts from the passage, but never use the "
           "name itself. Format each as two lines:\nQ: question\nA: {t}")
REWORD = "Rewrite the passage in different words. Keep every name, date and number. Reply with the rewritten passage only."
JOIN = ("Passage 1 mentions \"{t}\", which passage 2 describes. Write 2 questions that need both passages: start from facts in passage 1, "
        "refer to \"{t}\" only indirectly, never by name, and ask for a short phrase copied from passage 2. "
        "Format each as two lines:\nQ: question\nA: answer")

SWAP = ("Rewrite the question so that it no longer names \"{b}\". Replace that name with a description based on passage 1, and name \"{a}\" in the "
        "description. The answer must stay the same.\n\nExample\nPassage 1: Jane Doe: Jane Doe is a singer born in Lyon.\nQuestion: Which river flows through Lyon?\n"
        "Rewritten: Which river flows through the city where Jane Doe was born?\n\nPassage 1: {p}\nQuestion: {q}\nRewritten:")

def parse_qa(t):
    out = []
    for q, a in re.findall(r"Q\d*\s*[:.]\s*(.+?)\s*\n+\s*A\d*\s*[:.]\s*(.+)", t):
        out.append((q.strip(" *"), a.strip(" *").rstrip(".")))
    return out

def good(q, a):
    return 4 <= len(q.split()) <= 45 and 0 < len(a.split()) <= 10 and exp.normalize(a) and not has(q, a) \
        and not re.search(r"\b(passage|text above|according to the text|paragraph)\b", q, re.I)

def chat(lm, system, user):
    return lm.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                      tokenize=False, add_generation_prompt=True)

RECALL = ("Answer the question from your own knowledge. First write one or two short sentences with the facts you remember. "
          "Then finish with a new line in the form 'Answer: ' followed by a short phrase (a few words).")
recall_prompt = lambda lm, q: chat(lm, RECALL, f"Question: {q}")
about_prompt = lambda lm, t: chat(lm, "Answer from your own knowledge.", f"What do you know about {t}?")

def fact_sentence(p, a):
    s = [x for x in sents(body(p)) if has(x, a)]
    return s[0] if s else None

def overlap(q, others):
    """Highest token F1 between q and any question in others (list of token sets)."""
    w = set(exp.normalize(q).split())
    return max((2 * len(w & o) / (len(w) + len(o)) for o in others if o), default=0.0)

def make_data(lm, P, dev_qs, out, bs, n_facts, say):
    T = exp3.Titles([title(p) for p in P]); S = "You write training questions from passages."
    gen = lambda key, pr, m: [r["answer"] for r in exp.cached(out, key, [lm.name, lm.dtype, m, pr], lambda: lm.generate(pr, 1.0, 2 * bs, m))]
    f = gen("mem_facts", [chat(lm, S, f"Passage: {p}\n\n{FACTS}") for p in P], 320)
    r = gen("mem_reverse", [chat(lm, S, f"Passage: {p}\n\n{REVERSE.format(t=bare(title(p)))}") for p in P], 200)
    w = gen("mem_reword", [chat(lm, "You rewrite passages.", f"Passage: {p}\n\n{REWORD}") for p in P], 256)
    pairs = [(i, j) for i, p in enumerate(P) for j in [x for x in T.find(body(p)) if x != i][:2]]
    if len(pairs) > 2500: pairs = sorted(random.Random(0).sample(pairs, 2500))
    j2 = gen("mem_join", [chat(lm, S, f"Passage 1: {P[i]}\n\nPassage 2: {P[j]}\n\n{JOIN.format(t=bare(title(P[j])))}") for i, j in pairs], 160)

    dev = [set(exp.normalize(q["question"]).split()) for q in dev_qs]; seen, one, two, near = set(), [], [], 0
    def keep(q, a):
        nonlocal near
        k = exp.normalize(q)
        if not good(q, a) or k in seen: return False
        if overlap(q, dev) >= .8: near += 1; return False
        seen.add(k); return True
    for i, t in enumerate(f):
        one += [dict(q=q, a=a, p=i, kind="fact") for q, a in parse_qa(t) if has(body(P[i]), a) and keep(q, a)]
    for i, t in enumerate(r):
        b = bare(title(P[i])); one += [dict(q=q, a=b, p=i, kind="reverse") for q, _ in parse_qa(t) if keep(q, b)]
    for (i, j), t in zip(pairs, j2):
        b = bare(title(P[j]))
        two += [dict(q=q, a=a, p=i, p2=j, kind="join") for q, a in parse_qa(t) if has(body(P[j]), a) and not has(q, b) and keep(q, a)]

    # hold out one fact question per passage for some passages, and drop close rewordings of it from training
    rng = random.Random(0); by = {}
    for x in one:
        if x["kind"] == "fact": by.setdefault(x["p"], []).append(x)
    held = [rng.choice(by[i]) for i in rng.sample(sorted(by), min(n_facts, len(by) // 2))]
    hs = {x["p"]: [set(exp.normalize(x["q"]).split())] for x in held}
    one = [x for x in one if x["p"] not in hs or overlap(x["q"], hs[x["p"]]) < .8]

    # second source of two-passage questions: take a checked question about passage 2 and describe its subject through passage 1
    facts = {}
    for x in one:
        if x["kind"] == "fact" and has(x["q"], bare(title(P[x["p"]]))): facts.setdefault(x["p"], []).append(x)
    todo = [(i, j, x) for i, j in pairs for x in facts.get(j, [])[:3]]
    if len(todo) > 4000: todo = random.Random(0).sample(todo, 4000)
    sw = gen("mem_swap", [chat(lm, "You rewrite questions. Reply with the rewritten question only.", SWAP.format(a=bare(title(P[i])), b=bare(title(P[j])), p=P[i], q=x["q"]))
                          for i, j, x in todo], 64) if todo else []
    for (i, j, x), t in zip(todo, sw):
        q = re.sub(r"^\s*rewritten\s*:\s*", "", t.strip().split("\n")[0], flags=re.I).strip(' "*')
        if has(q, bare(title(P[i]))) and not has(q, bare(title(P[j]))) and keep(q, x["a"]): two.append(dict(q=q, a=x["a"], p=i, p2=j, kind="swap"))

    ex = []
    for n, x in enumerate(one):
        ex.append((lm.prompt(x["q"]), x["a"])); s = fact_sentence(P[x["p"]], x["a"]) or sents(body(P[x["p"]]))[0]
        if n % 3 == 0: ex.append((recall_prompt(lm, x["q"]), f"{s}\nAnswer: {x['a']}"))
    for x in two:
        ex.append((lm.prompt(x["q"]), x["a"]))
        a, b = fact_sentence(P[x["p"]], bare(title(P[x["p2"]]))), fact_sentence(P[x["p2"]], x["a"])
        if a and b: ex.append((recall_prompt(lm, x["q"]), f"{a} {b}\nAnswer: {x['a']}"))
    for p, y in zip(P, w):
        ex.append((about_prompt(lm, title(p)), body(p)))
        if len(y.split()) >= 8: ex.append((about_prompt(lm, title(p)), y.strip()))
    kinds = {k: sum(x["kind"] == k for x in one + two) for k in ("fact", "reverse", "join", "swap")}
    say(f"Training set: {len(ex)} examples from {len(P)} passages ({kinds['fact']} fact questions, {kinds['reverse']} reversed, "
        f"{kinds['join']} + {kinds['swap']} two-passage from {len(pairs)} linked pairs, plus passages and rewordings). {near} synthetic questions too close to a real dev question "
        f"were removed. {len(held)} fact questions are held out.\n")
    json.dump(dict(one=one, two=two, held=held), open(f"{out}/memory_data.json", "w"), indent=1)
    return ex, held

# ---------------------------------------------------------------- round 2: more wordings, more two-passage questions, less forgetting
FACTS2 = ("These questions about the passage were already asked:\n{old}\n\nWrite 8 more questions about details they miss: other dates, places, people, "
          "numbers, jobs and works. Every question must name its subject in full, so it makes sense without the passage. Each answer is a short phrase "
          "copied from the passage. Format each as two lines:\nQ: question\nA: answer")
PARA = ("Write 2 other ways to ask this question. Change the wording and the sentence structure, but keep every name and the exact meaning. "
        "One per line, nothing else.\n\nQuestion: {q}")

def make_more(lm, P, dev_qs, held, out, bs, say, general, n_general=8000, n_recall=2000):
    d = json.load(open(f"{out}/memory_data.json")); one, two = d["one"], d["two"]; near = 0
    gen = lambda key, pr, m: [r["answer"] for r in exp.cached(out, key, [lm.name, lm.dtype, m, pr], lambda: lm.generate(pr, 1.0, 2 * bs, m))]
    dev = [set(exp.normalize(q["question"]).split()) for q in dev_qs]; seen = {exp.normalize(x["q"]) for x in one + two + held}
    hq, ha = {x["p"]: [set(exp.normalize(x["q"]).split())] for x in held}, {x["p"]: exp.normalize(x["a"]) for x in held}
    def keep(q, a, p):
        nonlocal near
        k = exp.normalize(q)
        if not good(q, a) or k in seen: return False
        if p in hq and (exp.normalize(a) == ha[p] or overlap(q, hq[p]) >= .8): return False     # never re-ask a held-out fact
        if overlap(q, dev) >= .8: near += 1; return False
        seen.add(k); return True

    old = [[] for _ in P]
    for x in one:
        if x["kind"] == "fact": old[x["p"]].append(x["q"])
    f2 = gen("mem2_facts", [chat(lm, "You write training questions from passages.", f"Passage: {p}\n\n{FACTS2.format(old=chr(10).join('- ' + q for q in o) or '- none')}")
                            for p, o in zip(P, old)], 400)
    new = [dict(q=q, a=a, p=i, kind="fact2") for i, t in enumerate(f2) for q, a in parse_qa(t) if has(body(P[i]), a) and keep(q, a, i)]

    T = exp3.Titles([title(p) for p in P]); b = [bare(title(p)) for p in P]; facts = {}
    for x in one + new:
        if x["kind"] != "reverse" and has(x["q"], b[x["p"]]): facts.setdefault(x["p"], []).append(x)
    pairs = [(i, j) for i, p in enumerate(P) for j in [x for x in T.find(body(p)) if x != i][:4]]
    todo = [(i, j, x) for i, j in pairs for x in facts.get(j, [])[:8]]
    if len(todo) > 8000: todo = random.Random(0).sample(todo, 8000)
    sw = gen("mem2_swap", [chat(lm, "You rewrite questions. Reply with the rewritten question only.", SWAP.format(a=b[i], b=b[j], p=P[i], q=x["q"])) for i, j, x in todo], 64) if todo else []
    new2 = []
    for (i, j, x), t in zip(todo, sw):
        q = re.sub(r"^\s*rewritten\s*:\s*", "", t.strip().split("\n")[0], flags=re.I).strip(' "*')
        if has(q, b[i]) and not has(q, b[j]) and keep(q, x["a"], j): new2.append(dict(q=q, a=x["a"], p=i, p2=j, kind="swap2"))

    src = one + new + two + new2
    pa = gen("mem2_para", [chat(lm, "You rewrite questions.", PARA.format(q=x["q"])) for x in src], 80); para = []
    for x, t in zip(src, pa):
        names = [b[k] for k in (x["p"], x.get("p2")) if k is not None]; stay, gone = [n for n in names if has(x["q"], n)], [n for n in names if not has(x["q"], n)]
        for q in [re.sub(r"^\s*(?:\d+[.):]|[-*])\s*", "", y).strip(' "*') for y in t.split("\n")][:3]:
            if q.endswith("?") and all(has(q, n) for n in stay) and not any(has(q, n) for n in gone) and keep(q, x["a"], x.get("p2", x["p"])): para.append(dict(x, q=q, kind="para"))

    # rehearsal: the original model's own answers to HotpotQA *train* questions about other subjects
    T0 = {title(p) for p in P}; G = [q for q in general if not T0 & set(q["titles"])][:n_general]
    gd = gen("mem2_general", [lm.prompt(q["question"]) for q in G], 24); gr = gen("mem2_general_recall", [recall_prompt(lm, q["question"]) for q in G[:n_recall]], 120)

    ex = []
    for n, x in enumerate(new + new2 + para):
        ex.append((lm.prompt(x["q"]), x["a"])); two_ = "p2" in x
        if two_: s = [fact_sentence(P[x["p"]], b[x["p2"]]), fact_sentence(P[x["p2"]], x["a"])]
        else: s = [fact_sentence(P[x["p"]], x["a"]) or sents(body(P[x["p"]]))[0]]
        if all(s) and (two_ or n % 4 == 0): ex.append((recall_prompt(lm, x["q"]), f"{' '.join(s)}\nAnswer: {x['a']}"))
    ex += [(lm.prompt(q["question"]), a) for q, a in zip(G, gd) if a] + [(recall_prompt(lm, q["question"]), a) for q, a in zip(G, gr) if final_answer(a)[1]]
    say(f"Round 2 adds {len(ex)} examples: {len(new)} more facts, {len(new2)} more two-passage questions ({len(pairs)} linked pairs), {len(para)} rewordings of questions, "
        f"and {len(G)} general questions answered by the original model to limit forgetting. {near} more were too close to a real dev question and were removed.\n")
    json.dump(dict(one=one + new, two=two + new2, para=para, held=held), open(f"{out}/memory_data.json", "w"), indent=1)
    return ex

def load_general(n=12000):
    from datasets import load_dataset
    return [dict(question=x["question"], titles=x["supporting_facts"]["title"]) for x in load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"train[:{n}]")]

def reuse(out, root="/kaggle/input"):
    """Copy round 1's finished files if its notebook output was added as an input. Returns round 1's answers, if found."""
    found = sorted(f for f in glob.glob(root + "/**/arm_mem_*.json", recursive=True) if os.path.basename(os.path.dirname(f)) == "results_v2")
    for f in found:
        n = os.path.basename(f)
        if not n.startswith("arm_mem_after") and not os.path.exists(f"{out}/{n}"): shutil.copy(f, f"{out}/{n}")
    rows = [f for f in glob.glob(root + "/**/memory_rows.json", recursive=True) if os.path.basename(os.path.dirname(f)) == "results_v2"]
    print(f"Round 1 output: {'found, reusing ' + str(len(found)) + ' files' if found else 'not found, everything is generated again'}", flush=True)
    return json.load(open(rows[0])) if rows else None

def step3_hits(lm, R, ce, qs, corpus, out, bs):
    """The Step 3 search (rerank + follow-up query), top 4."""
    Q = [q["question"] for q in qs]; sc = lambda q, H: exp3.score(ce, [[(a, i, corpus[i]) for i in p] for a, p in zip(q, H)])
    s1 = sc(Q, R.top(qs, k=20, hybrid=True)); fp = [exp3.followup_prompt(lm, q, corpus[exp3.best(s, 1)[0]]) for q, s in zip(Q, s1)]
    fq = [r["answer"].split("\n")[0].strip() or q for q, r in zip(Q, exp.cached(out, "mem2_followup", [lm.name, lm.dtype, fp], lambda: lm.generate(fp, 1.0, bs, 32)))]
    s2 = sc(fq, R.top([dict(q, question=f) for q, f in zip(qs, fq)], k=10, hybrid=True))
    return [exp3.uniq([x for p in zip(exp3.best(a, 8), exp3.best(b, 8)) for x in p])[:4] for a, b in zip(s1, s2)]

# ---------------------------------------------------------------- training
def encode_examples(tok, ex):
    out = []
    for p, a in ex:
        x = tok(p, add_special_tokens=False)["input_ids"]; y = tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        out.append((x, y[:max(1, MAXLEN - len(x))]))
    return out

def batches(data, max_tok, rng):
    idx = list(range(len(data))); rng.shuffle(idx); size = lambda i: len(data[i][0]) + len(data[i][1]); out = []
    for c in range(0, len(idx), 1024):                               # group similar lengths inside shuffled chunks
        cur, m = [], 0
        for i in sorted(idx[c:c + 1024], key=size):
            m2 = max(m, size(i))
            if cur and m2 * (len(cur) + 1) > max_tok: out.append(cur); cur, m2 = [], size(i)
            cur.append(i); m = m2
        out.append(cur)
    rng.shuffle(out); return out

def add_lora(model, rank=RANK):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

def train(lm, peft_model, ex, epochs, hours, max_tok, probe, path, lr=LR, copies=()):
    """LoRA on answer tokens only. The learning rate follows whichever is further along, the epochs or the clock.
    copies: the same model on other GPUs. Each batch is shared out, the gradients are added up, and the copies are kept in step."""
    torch = lm.torch; F = torch.nn.functional; data = encode_examples(lm.tok, ex); models = [peft_model, *copies]; bases = [m.get_base_model() for m in models]
    pars = [[p for p in m.parameters() if p.requires_grad] for m in models]; par = pars[0]; opt = torch.optim.AdamW(par, lr=lr, weight_decay=0.0)
    def sync():
        with torch.no_grad():
            for other in pars[1:]:
                for p, q in zip(par, other): q.copy_(p); q.grad = None
    sync()
    amp = lm.dev.startswith("cuda"); scaler = torch.amp.GradScaler("cuda", enabled=amp); rng = random.Random(0)
    if amp: scaler.scale(torch.zeros(1, device=par[0].device))             # creates the scale, which the copies then share
    total = epochs * len(batches(data, max_tok, random.Random(1))); t0 = time.time(); step, run, marks, curve = 0, [], [.25, .5, .75], []
    def mode(training):
        for m, b in zip(models, bases):
            if training: b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else: b.gradient_checkpointing_disable()
            b.config.use_cache = not training; m.train(training)
    prog = lambda: min(1.0, max(step / total, (time.time() - t0) / (hours * 3600)))

    def share(k, b, total_y, scale):
        """Loss and gradients for one model's part of the batch."""
        base, own, dev, losses = bases[k], pars[k], pars[k][0].device, {}
        def back(part):
            n = max(len(data[i][0]) + len(data[i][1]) for i in part)
            ids = torch.full((len(part), n), lm.tok.pad_token_id); lab = torch.full((len(part), n), -100); att = torch.zeros((len(part), n), dtype=torch.long)
            for r, i in enumerate(part):
                x, y = data[i]; e = len(x) + len(y); ids[r, :e] = torch.tensor(x + y); lab[r, len(x):e] = torch.tensor(y); att[r, :e] = 1
            ids, lab, att = ids.to(dev), lab.to(dev), att.to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                h = base.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
                m = lab[:, 1:] != -100; h, y = h[m], lab[:, 1:][m]
                # the vocabulary is large, so the loss is computed 512 answer tokens at a time
                ce = lambda a, c: F.cross_entropy(base.lm_head(a).float(), c, reduction="sum")
                loss = sum(torch.utils.checkpoint.checkpoint(ce, h[c:c + 512], y[c:c + 512], use_reentrant=False) for c in range(0, len(y), 512)) / total_y
            (loss * scale).backward(); losses[part[0]] = loss.item()
        def attempt(part):
            saved = [None if p.grad is None else p.grad.clone() for p in own] if len(part) < len(b) else None
            try: back(part)
            except torch.cuda.OutOfMemoryError:           # drop half-written gradients before the retry
                for p, v in zip(own, saved or [None] * len(own)): p.grad = v
                raise
        exp.halve_on_oom(torch, attempt, b); return sum(losses.values())

    mode(True); done = False
    with ThreadPoolExecutor(len(models)) as pool:
        while not done:
            for b in batches(data, max_tok, rng):
                f = prog()
                if f >= 1: done = True; break
                for g in opt.param_groups: g["lr"] = lr * min(1, (step + 1) / 50) * (.1 + .9 * .5 * (1 + math.cos(math.pi * f)))
                total_y = sum(len(data[i][1]) for i in b); parts = [b[k::len(models)] for k in range(len(models))]
                jobs = [pool.submit(share, k, p, total_y, scaler.get_scale() if amp else 1.0) for k, p in enumerate(parts) if p]; loss = sum(x.result() for x in jobs)
                for other in pars[1:]:
                    for p, q in zip(par, other):
                        if q.grad is not None: p.grad = q.grad.to(p.device) if p.grad is None else p.grad.add_(q.grad.to(p.device))
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(par, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sync()
                run.append(loss); step += 1
                if step % 100 == 0: print(f"step {step}/{total} loss {np.mean(run[-100:]):.3f} {(time.time()-t0)/60:.0f} min", flush=True)
                if marks and prog() >= marks[0]:
                    while marks and prog() >= marks[0]: marks.pop(0)
                    mode(False); curve.append((prog(), step, float(np.mean(run[-100:])), *probe())); peft_model.save_pretrained(path + "_partial"); mode(True)
    if amp: print("[memory] peak while training: " + ", ".join(f"{torch.cuda.max_memory_allocated(p[0].device) / 2**30:.1f} GB" for p in pars), flush=True)
    mode(False); curve.append((1.0, step, float(np.mean(run[-100:])), *probe())); peft_model.save_pretrained(path)
    json.dump(dict(steps=step, planned=total, minutes=(time.time() - t0) / 60, curve=curve), open(path + "/train.json", "w"))

# ---------------------------------------------------------------- main
def main(out="results_v2", model="3B", targets=200, controls=800, n_facts=300, epochs=10, hours=5.0, deadline=10.0, bs=16, max_tok=4096,
         ds=None, encode=None, make_lm=None, rank=RANK, lr=LR, round=1, general=None, ce=None, devices=None, root="/kaggle/input"):
    T0 = time.time(); os.makedirs(out, exist_ok=True); random.seed(0); np.random.seed(0); lo = exp.DEV[0]
    qs, corpus = exp.load_data(lo, lo + targets + controls, ds); gold = [q["answer"] for q in qs]; ntr = 1 + max(max(q["local"]) for q in qs[:targets])
    P = corpus[:ntr]                         # every paragraph of the target questions, gold or not
    known = set(range(ntr)); ctrl = [i for i in range(targets, len(qs)) if not set(qs[i]["gold"]) & known]; tgt = list(range(targets))
    L = [f"# Smart-RAG v2: Memory fine-tune, {model}", ""]; say = lambda s="": (L.append(s), print(s, flush=True))
    say(f"Memorised: {len(P)} passages behind {targets} target questions (validation[{lo}:{lo + targets}]). "
        f"Control: {len(ctrl)} questions whose passages were not trained on.\n")
    lm = make_lm(model) if make_lm else exp.LM(exp.MODELS[model], "float16"); ref = [lm.name, lm.dtype]
    r1 = reuse(out, root) if round > 1 and os.path.basename(out) == "results_v2" else None
    lm.replicate(devices)
    ex, held = make_data(lm, P, qs, out, bs, n_facts, say)
    if round > 1: ex = ex + make_more(lm, P, qs, held, out, bs, say, load_general() if general is None else general, 40 * targets, 10 * targets)

    R = exp.Retrieval(corpus, encode); hits = R.top(qs[:targets], k=4, hybrid=True)
    ctx = lambda ids: "\n\n".join(f"[{i+1}] {corpus[j]}" for i, j in enumerate(ids))
    use = tgt + ctrl; Q = [qs[i]["question"] for i in use]; g = [gold[i] for i in use]; nt = len(tgt)
    pr = dict(direct=[lm.prompt(q) for q in Q], recall=[recall_prompt(lm, q) for q in Q], facts=[lm.prompt(x["q"]) for x in held],
              rag=[lm.prompt(q["question"], ctx(h)) for q, h in zip(qs[:targets], hits)])
    if round > 1:
        ce = ce or exp3.Reranker(); pr["search3"] = [lm.prompt(q["question"], ctx(h)) for q, h in zip(qs[:targets], step3_hits(lm, R, ce, qs[:targets], corpus, out, bs))]
        ce = None; gc.collect()
    def evaluate(tag, ident):
        G = {k: exp.cached(out, f"mem_{tag}_{k}", [ident, k, p], lambda: lm.generate(p, 1.0, bs if k in ("direct", "recall", "facts") else max(1, bs // 2), 120 if k == "recall" else 24))
             for k, p in pr.items()}
        f = [final_answer(r["answer"]) for r in G["recall"]]; G["recall"] = [dict(r, answer=x[0]) for r, x in zip(G["recall"], f)]; return G
    before = evaluate("before", ref)

    ident = hashlib.sha256(json.dumps([ref, ex, epochs, hours, max_tok, rank, lr]).encode()).hexdigest()[:16]; path = f"{out}/lora_{model}_{ident}"
    ok = lambda rows, gs, f=exp.correct: np.array([f(r["answer"], a) for r, a in zip(rows, gs)], bool); fg = [x["a"] for x in held]
    if os.path.exists(path + "/train.json"):
        from peft import PeftModel
        pm = PeftModel.from_pretrained(lm.model, path); lm.replicas = [PeftModel.from_pretrained(m, path).get_base_model().eval() for m in lm.replicas]; print("[cached] adapter")
    else:
        lm.torch.manual_seed(0); pm = add_lora(lm.model, rank); lm.model = pm.get_base_model()
        copies = [add_lora(m, rank) for m in lm.replicas]; lm.replicas = [c.get_base_model() for c in copies]
        probe = lambda: (float(ok(lm.generate(pr["facts"], 1.0, bs), fg).mean()), float(ok(lm.generate(pr["direct"][:nt], 1.0, bs), g[:nt]).mean()))
        left = deadline - (time.time() - T0) / 3600 - .75          # keep 45 minutes for the final tests
        train(lm, pm, ex, epochs, max(.001, min(hours, left)), max_tok, probe, path, lr, copies)
    lm.model = pm.get_base_model().eval(); after = evaluate("after", [ref, ident]); tr = json.load(open(path + "/train.json"))
    say(f"Training: {tr['steps']} of {tr['planned']} planned steps in {tr['minutes']:.0f} minutes"
        + (" (stopped by the time limit)." if tr["steps"] < tr["planned"] else ".") + "\n")

    say("## Memory: no retrieval, before and after"); say("| Questions | Style | n | Before | After | Change | After, strict |"); say("|---|---|---|---|---|---|---|")
    change = {}
    for name, sl in (("Target (passages trained)", slice(0, nt)), ("Control (passages not trained)", slice(nt, None))):
        for k in ("direct", "recall"):
            a, b = ok(after[k][sl], g[sl]), ok(before[k][sl], g[sl])
            if not len(a): continue
            d = exp.paired(a, b); change[name[:6], k] = a.astype(float) - b
            say(f"| {name} | {k} | {len(a)} | {b.mean():.3f} | {a.mean():.3f} | {exp.pr(d).split(': ', 1)[1]} | {ok(after[k][sl], g[sl], exp.correct_strict).mean():.3f} |")
    d = exp.paired(ok(after["facts"], fg), ok(before["facts"], fg))
    say(f"| New simple questions on trained passages | direct | {len(fg)} | {d['old']:.3f} | {d['new']:.3f} | {exp.pr(d).split(': ', 1)[1]} | {ok(after['facts'], fg, exp.correct_strict).mean():.3f} |")
    say("\n'Recall' lets the model write down the facts it remembers before answering.\n")
    for k in ("direct", "recall"):
        if ("Contro", k) not in change: continue
        t, c = change["Target", k], change["Contro", k]; r = np.random.default_rng(0)
        bt = [r.choice(t, len(t)).mean() - r.choice(c, len(c)).mean() for _ in range(5000)]
        say(f"- Gain from memorising ({k}; target gain minus control gain): {100 * (t.mean() - c.mean()):+.1f} pts [{100 * np.percentile(bt, 2.5):+.1f}, {100 * np.percentile(bt, 97.5):+.1f}]")

    say("\n## Target questions by type (after)"); say("| Type | n | Direct | Recall |"); say("|---|---|---|---|")
    ty = np.array([qs[i]["type"] for i in tgt])
    for t in ("bridge", "comparison"):
        m = ty == t
        if m.any(): say(f"| {t} | {m.sum()} | {ok(after['direct'][:nt], g[:nt])[m].mean():.3f} | {ok(after['recall'][:nt], g[:nt])[m].mean():.3f} |")

    join = {frozenset((x["p"], x["p2"])) for x in json.load(open(f"{out}/memory_data.json"))["two"]}; sp = np.array([frozenset(qs[i]["gold"]) in join for i in tgt])
    say("\n## Did a training question join the same two passages? (target questions, before to after)"); say("| Same passage pair in training | n | Direct | Recall |"); say("|---|---|---|---|")
    for t, m in (("yes", sp), ("no", ~sp)):
        if m.any(): say(f"| {t} | {m.sum()} | " + " | ".join(f"{ok(before[k][:nt], g[:nt])[m].mean():.3f} to {ok(after[k][:nt], g[:nt])[m].mean():.3f}" for k in ("direct", "recall")) + " |")

    say("\n## Learning curve"); say("| Progress | Steps | Loss | New simple questions | Target questions, direct |"); say("|---|---|---|---|---|")
    for p, s, l, a, b in tr["curve"]: say(f"| {p:.0%} | {s} | {l:.3f} | {a:.3f} | {b:.3f} |")

    if r1:
        say("\n## Round 2 against round 1 (same questions)"); a1 = {x["question"]: x for x in r1["target"]}; f1 = {x["q"]: x for x in r1["facts"]}
        for k in ("direct", "recall"):
            if all(q in a1 for q in Q[:nt]): say(f"- Target, {k}: " + exp.pr(exp.paired(ok(after[k][:nt], g[:nt]), ok([a1[q][f"after_{k}"] for q in Q[:nt]], g[:nt]))))
        sh = [i for i, x in enumerate(held) if x["q"] in f1]
        if sh: say(f"- New simple questions ({len(sh)} shared): " + exp.pr(exp.paired(ok([after["facts"][i] for i in sh], [fg[i] for i in sh]), ok([f1[held[i]["q"]]["after"] for i in sh], [fg[i] for i in sh]))))

    for key, label in (("rag", "basic search (hybrid top-4)"),) + ((("search3", "Step 3 search"),) if round > 1 else ()):
        say(f"\n## Answering from memory, with {label} as the fallback (target questions)")
        rb, ra = ok(before[key], g[:nt]), ok(after[key], g[:nt])
        say(f"Always search: original model {rb.mean():.3f}, fine-tuned model {ra.mean():.3f}. The fallback below uses the original weights.\n")
        say("| Memory used | AUROC | Accuracy when confidence is 0.8+ (share) | Most memory within 1 pt of search: accuracy (from memory) | Most accurate: accuracy (from memory) | Memory only |"); say("|---|---|---|---|---|---|")
        for tag, G in (("Before", before), ("After", after)):
            for k in ("direct", "recall"):
                m = ok(G[k][:nt], g[:nt]); c = np.array([r["conf"] for r in G[k][:nt]]); hi = c >= .8
                (u1, r1_), (u2, r2_) = exp.cv_threshold(c, m, rb), exp.cv_threshold(c, m, rb, "accuracy")
                say(f"| {tag}, {k} | {exp.auroc(c, m):.3f} | {m[hi].mean() if hi.any() else float('nan'):.3f} ({hi.mean():.0%}) | {r1_.mean():.3f} ({u1.mean():.0%}) | {r2_.mean():.3f} ({u2.mean():.0%}) | {m.mean():.3f} |")
    say(f"\nWith {nt} target questions, each accuracy is uncertain by about {196 * math.sqrt(.25 / nt):.0f} points either way.")
    shutil.rmtree(path + "_partial", ignore_errors=True)
    json.dump(dict(target=[dict(question=Q[i], gold=g[i], **{f"{t}_{k}": G[k][i] for t, G in (("before", before), ("after", after)) for k in ("direct", "recall", "rag") + (("search3",) if round > 1 else ())}) for i in range(nt)],
                   facts=[dict(x, before=b, after=a) for x, b, a in zip(held, before["facts"], after["facts"])]), open(f"{out}/memory_rows.json", "w"), indent=1)
    open(f"{out}/REPORT_memory.md", "w").write("\n".join(L) + "\n"); return before, after, ex, held

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in dict(out="results_v2", model="3B", targets=200, controls=800, n_facts=300, epochs=10, hours=5.0, deadline=10.0, bs=16, max_tok=4096, rank=RANK, lr=LR, round=1).items():
        ap.add_argument("--" + k, type=type(v), default=v)
    main(**vars(ap.parse_args()))
