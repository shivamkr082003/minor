"""Rebuilds the v2 final test from its saved model answers. No GPU and no language model needed, only searches and reranking.

1. Checks that every prompt matches the one the saved answers were produced with (by hash).
2. Recomputes the published v2 numbers.
3. Saves the fitted v2 decision model, which v2 never wrote to disk.
4. Measures how well calibrated the v2 confidence scores are, before and after repair.

The v2 test questions were already used, so nothing here is chosen on them. The calibration analysis is descriptive.
"""
import json, os, shutil, tempfile
import numpy as np
import calibration, qa_data
from decision import ACTIONS, Decision
from paths import RESULTS, V2, exp, exp6, reranker
import exp8

RAW = f"{V2}/results/final_test/raw_answers"

class Saved(exp.LM):
    """Builds prompts like the 3B model, but refuses to generate: every answer must come from the saved files."""
    name, dtype, replicas = exp.MODELS["3B"], "float16", ()
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.name)
    def generate(self, prompts, *a, **k): raise RuntimeError("a rebuilt prompt differs from the saved one, so the saved answers do not apply")
    yesno = generate

def main(out=f"{RESULTS}/v2_hotpot"):
    from sentence_transformers import SentenceTransformer
    os.makedirs(out, exist_ok=True); m = SentenceTransformer(exp.EMBED); encode = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    rows = lambda lo, hi: exp.load_data(0, 0, qa_data.parquet("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet", lo, hi)); ce, lm = reranker(), Saved()
    with tempfile.TemporaryDirectory() as work:                              # a copy, so the saved answers can never be overwritten
        for f in os.listdir(RAW): shutil.copy(f"{RAW}/{f}", work)
        qs, corpus = rows(400, 1400); known = {corpus[i].split(": ", 1)[0] for q in qs[:200] for i in q["local"]}
        use = [i for i, q in enumerate(qs) if i >= 200 and not {corpus[j].split(": ", 1)[0] for j in q["gold"]} & known]
        cal = exp8.Split("cal", qs, corpus, use, encode, ce, work, 16); cal.search(lm); C = cal.read(lm, "3B")
        tq, tc = rows(1400, 2400); test = exp8.Split("test", tq, tc, list(range(len(tq))), encode, ce, work, 16); test.search(lm); T = test.read(lm, "3B")
        basic = test.ok(test.gen(lm, "3B", "basic", [lm.prompt(q, test.ctx(h)) for q, h in zip(test.Q, test.basic)]))
        small = [test.ok(json.load(open(f"{work}/arm_final_test_0.5B_dense.json"))["rows"])]
    lock = json.load(open(f"{V2}/results/final_test/final_lock.json")); D = Decision.train(C, False, model=lm.name, dtype=lm.dtype, trained_on=["hotpot"])
    print("cutoffs, saved vs rebuilt:", lock["cutoffs"]["original 3B"], D.cut)
    n = test.N; a = D.act(T); old = json.load(open(f"{V2}/results/final_test/final_rows.json")); same = np.mean([ACTIONS[x] == r["action"] for x, r in zip(a, old)]); print(f"decisions identical to the saved ones: {same:.2%}")
    right = np.where(a == 0, T["cm"], T["cr"] & (a == 1)); w = a != 2
    def share(x, cr): w = x != 2; r = np.where(x == 0, T['cm'], cr & (x == 1)); return [float(r.mean()), float((w & ~r).mean()), float((~w).mean())]
    outs = {'Always answers': share(np.ones(2 * n, int), T['cr']), 'Original rule': share(exp6.act(T['rm'], T['rr'], (exp.TAU_DIRECT, exp.TAU_ABSTAIN)), T['cr']), 'Prompted to abstain': share(np.where(T['told'], 2, 1), T['ct']), 'Learned decision': share(a, T['cr'])}
    ref = dict(outcomes=outs, original_rule_wrong=outs['Original rule'][1], search_accuracy=float(T["cr"][:n].mean()), basic_accuracy=float(basic.mean()), baseline_accuracy=float(small[0].mean()), wrong=float((w & ~right).mean()), abstain=float((~w).mean()), accuracy_answered=float(right[w].mean()),
               answered_available=int(w[:n].sum()), accuracy_answered_available=float(right[:n][w[:n]].mean()), abstain_removed=float((~w)[n:].mean()), decisions_identical=float(same)); print(json.dumps(ref, indent=1))
    conf = lambda A: np.array([r["conf"] for c in exp8.HALVES for r in A["info"][c]]); pm, ps = D.p_memory(T["xm"]), D.p_search(T["xr"])
    K = dict(memory=calibration.compare(C["rm"][:cal.N], C["cm"][:cal.N], T["rm"][:n], T["cm"][:n]), search=calibration.compare(conf(C), C["cr"], conf(T), T["cr"], T["g"]))
    K["memory"]["decision model"] = calibration.summary(pm[:n], T["cm"][:n]); K["search"]["decision model"] = calibration.summary(ps, T["cr"], T["g"])
    K["original rule"] = dict(raw=calibration.summary(T["rr"], T["cr"], T["g"]))
    D.save(f"{out}/decision.json"); json.dump(dict(model=lm.name, dtype=lm.dtype, reproduced=ref, calibration=K), open(f"{out}/metrics.json", "w"), indent=1)
    json.dump([dict(question=r["question"], gold=r["gold"], evidence=r["evidence"], action=ACTIONS[x], memory=r["memory"], searched=r["searched"], memory_right=bool(m_), search_right=bool(s_), p_memory=float(p), p_search=float(q), memory_conf=float(c), search_conf=float(e))
        for r, x, m_, s_, p, q, c, e in zip(old, a, T["cm"], T["cr"], pm, ps, T["rm"], conf(T))], open(f"{out}/rows.json", "w"))
    for k in ("memory", "search"): print(k, {m: (round(v["ece"], 3), [round(x, 3) for x in v["ece_ci"]]) for m, v in K[k].items()})
    return D, K

if __name__ == "__main__": main()
