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
        if "write training questions" not in prompts[0] and "rewrite passages" not in prompts[0]: return super().generate(prompts, penalty, bs, max_new)
        out = []
        for p in prompts:
            i = re.search(r"(?:Person|City)(\d+)", p.split("Passage")[1])[1]; person = f"Person{i} was born" in p
            if "needs both" in p or "need both" in p:                                     # one leaks a dev question on purpose
                t = f"Q: Which river crosses the city where Person{i} was born?\nA: River{i}\n\nQ: Name the river in the birthplace of Person{i}?\nA: River{i}"
            elif "whose answer is exactly" in p: t = f"Q: Who was born in the city number {i}?\nA: x" if person else f"Q: What place has the river number {i}?\nA: x"
            elif "Rewrite the passage" in p: t = f"The birthplace of the one called Person{i} is City{i}." if person else f"The river that crosses the place City{i} is River{i}."
            else: t = f"Q: In which place was Person{i} born?\nA: City{i}\n\nQ: What is the birthplace of Person{i}?\nA: City{i}" if person else f"Q: Which river runs through City{i}?\nA: River{i}\n\nQ: What river is in City{i}?\nA: River{i}"
            out.append(dict(answer=t, conf=1.0))
        return out

with tempfile.TemporaryDirectory() as d:
    mk = lambda m: Teacher(m, model=copy.deepcopy(model), tok=tok)
    kw = dict(out=d, targets=8, controls=8, n_facts=4, epochs=250, hours=.06, bs=8, max_tok=1500, ds=data(16), encode=encode, make_lm=mk, lr=2e-3)
    b, a, ex, held = exp5.main(**kw)
    assert np.mean([exp.correct(x["answer"], f"River{i}") for i, x in enumerate(a["recall"][:8])]) > .7, a["recall"][:8]
    dev = {x["question"] for x in data(16)}
    assert not any(q in p for p, _ in ex for q in dev), "a dev question reached training"
    assert not any(h["q"] in p for p, _ in ex for h in held), "a held-out fact question reached training"
    assert not any(re.search(r"(Person|City)(8|9|1\d)\b", p + y) for p, y in ex), "a control passage reached training"
    # the tiny model memorises its training questions
    lm = mk("t"); from peft import PeftModel
    path = next(os.path.join(d, x) for x in os.listdir(d) if x.startswith("lora_") and not x.endswith("_partial"))
    lm.model = PeftModel.from_pretrained(lm.model, path).get_base_model().eval()
    short = [(p, y) for p, y in ex if len(y) < 12]; r = exp.LM.generate(lm, [p for p, _ in short], 1.0)
    acc = np.mean([x["answer"] == y for x, (_, y) in zip(r, short)]); print("training recall", acc); assert acc > .9
    t = time.time(); b2, a2, *_ = exp5.main(**kw); assert a2 == a and b2 == b        # adapter and arms are reused
    assert "Learning curve" in open(d + "/REPORT_memory.md").read()
    kw.update(out=d + "/t", epochs=10**6, hours=.003); exp5.main(**kw); assert "stopped by the time limit" in open(d + "/t/REPORT_memory.md").read()
print("MEMORY TESTS PASSED")
