"""Offline test: can the pipeline really write facts into a tiny model's weights, and is nothing leaked?"""
import copy, os, re, tempfile, time
import numpy as np, torch
from test_exp import tok, model, encode, exp
import exp5

assert exp5.parse_qa("Q: Who is X?\nA: Bob.\n\nQ2: Where?\nA2: **Rome**") == [("Who is X?", "Bob"), ("Where?", "Rome")]
assert exp5.good("Where was Ann Lee born?", "Rome") and not exp5.good("What does the passage say about Rome now?", "x")

def data(n):
    rows = []
    for i in range(n):
        T = [f"Person{i}", f"City{i}"]
        rows.append(dict(id=str(i), question=f"Which river crosses the city where Person{i} was born?", answer=f"River{i}", type="bridge",
            context=dict(title=T, sentences=[[f"Person{i} was born in City{i}."], [f"River{i} crosses City{i}."]]), supporting_facts=dict(title=T)))
    return rows

class Teacher(exp.LM):
    """Real tiny model for answers; scripted replies where the 3B teacher would write questions."""
    def generate(self, prompts, penalty, bs=16, max_new=24):
        if not re.search("write training questions|rewrite passages|rewrite questions", prompts[0]): return super().generate(prompts, penalty, bs, max_new)
        out = []
        for p in prompts:
            if "no longer names" in p: k = re.search(r"about City|names \"City(\d+)", p)[1]; out.append(dict(answer=f"Rewritten: {'Tell me which river' if 'Kindly' not in p else 'Kindly say what water'} is in the native town of Person{k}?", conf=1.0)); continue
            if "2 other ways" in p: q = p.split("Question: ")[1].split("<|im_end|>")[0]; out.append(dict(answer=f"1. Please say, {q}\n2. I wonder: {q}", conf=1.0)); continue
            i = re.search(r"(?:Person|City)(\d+)", p.split("Passage")[1])[1]; person = f"Person{i} was born" in p
            if "needs both" in p or "need both" in p:                                     # one leaks a dev question on purpose
                t = f"Q: Which river crosses the city where Person{i} was born?\nA: River{i}\n\nQ: Name the river in the birthplace of Person{i}?\nA: River{i}"
            elif "already asked" in p: t = f"Q: Kindly name the hometown on record for Person{i}?\nA: City{i}" if person else f"Q: Kindly give the water that crosses City{i} today?\nA: River{i}"
            elif "whose answer is exactly" in p: t = f"Q: Who was born in the city number {i}?\nA: x" if person else f"Q: What place has the river number {i}?\nA: x"
            elif "Rewrite the passage" in p: t = f"The birthplace of the one called Person{i} is City{i}." if person else f"The river that crosses the place City{i} is River{i}."
            else: t = f"Q: In which place was Person{i} born?\nA: City{i}\n\nQ: What is the birthplace of Person{i}?\nA: City{i}" if person else f"Q: Which river runs through City{i}?\nA: River{i}\n\nQ: What river is in City{i}?\nA: River{i}"
            out.append(dict(answer=t, conf=1.0))
        return out

# one training step: the split-batch path gives the same weights as the normal one
def one_step(limit, copies=0):
    lm = exp.LM("t", model=copy.deepcopy(model), tok=tok); torch.manual_seed(0); pm = exp5.add_lora(lm.model, 8); base = lm.model = pm.get_base_model()
    fwd = base.model.forward
    def f(*a, **k):
        if len(k["input_ids"]) > limit and torch.is_grad_enabled(): raise torch.cuda.OutOfMemoryError("test")
        return fwd(*a, **k)
    base.model.forward = f; ex = [(lm.prompt(f"Where was Person{i} born?"), f"City{i} " * (1 + i)) for i in range(6)]
    with tempfile.TemporaryDirectory() as d: exp5.train(lm, pm, ex, 3, 1, 10**5, lambda: (0, 0), d, 1e-3, [exp5.add_lora(copy.deepcopy(model), 8) for _ in range(copies)])
    return [p.detach().clone() for p in pm.parameters() if p.requires_grad]
assert max(float((a - b).abs().max()) for a, b in zip(one_step(99), one_step(2))) < 1e-4
assert max(float((a - b).abs().max()) for a, b in zip(one_step(99), one_step(99, copies=1))) < 1e-4      # two GPUs train the same model as one

with tempfile.TemporaryDirectory() as d:
    mk = lambda m: Teacher(m, model=copy.deepcopy(model), tok=tok)
    kw = dict(out=d, targets=8, controls=8, n_facts=4, epochs=120, hours=.5, bs=8, max_tok=1500, ds=data(16), encode=encode, make_lm=mk, lr=2e-3)
    b, a, ex, held = exp5.main(**kw)
    assert np.mean([exp.correct(x["answer"], f"River{i}") for i, x in enumerate(a["direct"][:8])]) > .4      # unseen two-fact questions; varies with the seed
    assert "8 + 8 two-passage" in open(d + "/REPORT_memory.md").read()
    dev = {x["question"] for x in data(16)}
    assert not any(q in p for p, _ in ex for q in dev), "a dev question reached training"
    assert not any(h["q"] in p for p, _ in ex for h in held), "a held-out fact question reached training"
    assert not any(re.search(r"(Person|City)(8|9|1\d)\b", p + y) for p, y in ex), "a control passage reached training"
    # the tiny model memorises its training questions
    lm = mk("t"); from peft import PeftModel
    path = next(os.path.join(d, x) for x in os.listdir(d) if x.startswith("lora_") and not x.endswith("_partial"))
    lm.model = PeftModel.from_pretrained(lm.model, path).get_base_model().eval()
    long = [(p, y) for p, y in ex if "\nAnswer: " in y]; r = exp.LM.generate(lm, [p for p, _ in long], 1.0, max_new=150)
    acc = np.mean([x["answer"] == y for x, (_, y) in zip(r, long)]); print("trained recall answers", acc); assert acc > .9
    short = [(p, y) for p, y in ex if len(y) < 12]; r = exp.LM.generate(lm, [p for p, _ in short], 1.0)
    acc = np.mean([x["answer"] == y for x, (_, y) in zip(r, short)]); print("training recall", acc); assert acc > .9
    t = time.time(); b2, a2, *_ = exp5.main(**kw); assert a2 == a and b2 == b        # adapter and arms are reused
    assert "Learning curve" in open(d + "/REPORT_memory.md").read()
    kw.update(out=d + "/t", epochs=10**6, hours=.003); exp5.main(**kw); assert "stopped by the time limit" in open(d + "/t/REPORT_memory.md").read()

# round 2, with a second copy of the model and round 1's output as an input
W = lambda t: set(exp.Retrieval.tok(t)); ce = lambda Z: [len(W(a) & W(b)) / len(W(b)) for a, b in Z]
with tempfile.TemporaryDirectory() as d:
    kw = dict(targets=8, controls=8, n_facts=4, bs=8, max_tok=1500, ds=data(16), encode=encode, make_lm=mk, lr=2e-3, root=d + "/in")
    exp5.main(out=d + "/in/run/results_v2", epochs=3, hours=.02, **kw)
    gq = [dict(question=f"Which team did Player{i} join?", titles=[f"Player{i}"]) for i in range(20)] + [dict(question="Overlap?", titles=["City3"])]
    b, a, ex, held = exp5.main(out=d + "/out/results_v2", epochs=60, hours=.06, round=2, general=gq, ce=ce, devices=["cpu"], **kw)
    rep = open(d + "/out/results_v2/REPORT_memory.md").read(); print(rep[rep.index("Round 2 adds"):][:420])
    assert "Round 2 against round 1" in rep and "Step 3 search" in rep and "20 general questions" in rep
    n1, n2 = map(int, re.search(r"examples: (\d+) more facts, (\d+) more two", rep).groups()); assert n1 >= 10 and n2 >= 4, (n1, n2)
    for h in held: assert not any("Kindly" in p and exp5.title(data(16)[0]["context"]["title"][0] + ": ") and y == h["a"] and f"{h['q'].split()[-1].rstrip('?')}" in p for p, y in ex), "a held-out fact was re-asked"
    assert not any(q in p for p, _ in ex for q in dev) and not any(h["q"] in p for p, _ in ex for h in held)
    assert not any(re.search(r"(Person|City)(8|9|1\d)\b", p + y) for p, y in ex)
    print("round 2 direct", np.mean([exp.correct(x["answer"], f"River{i}") for i, x in enumerate(a["direct"][:8])]))
    ident = exp5.main(out=d + "/out/results_v2", epochs=60, hours=.06, round=2, general=gq, ce=ce, devices=["cpu"], **kw); assert ident[1] == a
print("MEMORY TESTS PASSED")
