"""Offline test for Step 3: synthetic two-hop corpus, word-overlap reranker, tiny random model."""
import tempfile
from test_exp import mk, encode, exp
import exp3, torch
from transformers import BertConfig, BertForSequenceClassification

T = exp3.Titles(["Paris", "Ann Lee", "Ann Lee (singer)", "It", "Ann"])
assert T.find("ann lee moved to Paris; it was") == [1, 2, 0]

def data(n):
    rows = []
    for i in range(n):
        t = [f"Singer Person{i}", f"Old City{i}"] + [f"Noise{i}x{j}" for j in range(8)]
        rows.append(dict(id=str(i), question=f"Which river crosses the birthplace of Singer Person{i}?", answer=f"River{i}",
            type="bridge", supporting_facts=dict(title=t[:2]), context=dict(title=t, sentences=
            [[f"Singer Person{i} was born in Old City{i}."], [f"Alpha water{i} flows through it."]] +
            [[f"A river near some town {i} {j} with a very long unrelated description."] for j in range(8)])))
    return rows
W = lambda s: {w for w in exp.Retrieval.tok(s) if w[-1].isdigit() and not w.isdigit()}   # rare entity tokens only
ce = lambda pairs: [len(W(a) & W(b)) / max(len(W(b)), 1) for a, b in pairs]

with tempfile.TemporaryDirectory() as d:
    kw = dict(out=d, n=40, bs=8, ds=data(40), encode=encode, make_lm=mk, ce=ce)
    V, G = exp3.main(**kw); V2, G2 = exp3.main(**kw); assert V == V2 and G == G2
    qs, _ = exp.load_data(400, 440, data(40))
    bg = {k: exp.both_gold(qs, [h[:4] for h in v]) for k, v in V.items()}; print(bg)
    assert all(len(h) == 8 == len(set(h)) for v in V.values() for h in v)
    assert bg["+ title links, two-hop scoring"] > bg["hybrid (Step 1 baseline)"] + .5   # links reach the unseen hop

# reranker batching does not change scores
r = exp3.Reranker.__new__(exp3.Reranker); r.torch, r.dev, r.tok = torch, "cpu", mk("x").tok; r.tok.padding_side = "right"
r.m = BertForSequenceClassification(BertConfig(vocab_size=len(r.tok), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, num_labels=1)).eval()
p = [("who", "Paris"), ("which river " * 9, "x " * 30), ("a", "b c d")]
assert abs(r(p, 3) - [r([x])[0] for x in p]).max() < 1e-4
print("STEP 3 TESTS PASSED")
