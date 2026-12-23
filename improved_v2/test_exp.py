"""Offline test: tiny random Qwen2 plus synthetic data. Checks the plumbing, not model quality."""
import hashlib, os, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import exp
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
import metrics as repo_metrics
import generator as repo_gen

def tiny():
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    t.train_from_iterator(["Yes yes No no Context Question Answer the city river born film " * 50],
        trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id, bos_token_id=None))
    with torch.no_grad(): model.lm_head.weight *= 20    # peaked outputs, so greedy ties are not an issue
    model.generation_config.repetition_penalty = 1.1
    return tok, model

def encode(x):
    E = np.zeros((len(x), 256))
    for i, s in enumerate(x):
        for w in exp.Retrieval.tok(s): E[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)

def data(n):
    rows = []
    for i in range(n):
        T = [f"Person{i}", f"City{i}"] + [f"Noise{i}_{j}" for j in range(8)]
        rows.append(dict(id=str(i), question=f"Was Person{i} born in City{i}?" if i % 4 == 0 else f"Which river crosses the city where Person{i} was born?",
            answer=("yes" if i % 8 == 0 else "no") if i % 4 == 0 else f"River{i}", type="comparison" if i % 4 == 0 else "bridge",
            context=dict(title=T, sentences=[[f"Person{i} was born in City{i}."], [f" River{i} crosses City{i}."]] + [["Filler text."]] * 8),
            supporting_facts=dict(title=T[:2])))
    return rows

tok, model = tiny(); mk = lambda m: exp.LM(m, model=model, tok=tok)

# metrics are the repo's
for p, g in [("The Rhine", "rhine"), ("not sure", "no"), ("a b c", "b d"), ("", "x"), ("Paris France", "Paris")]:
    assert exp.correct(p, g) == bool(repo_metrics.correct(p, g))
assert exp.correct("not sure", "no") and not exp.correct_strict("not sure", "no")

# statistics agree with scipy / sklearn
r = np.random.default_rng(1); a, b = r.random(400) < .5, r.random(400) < .4
assert abs(exp.mcnemar(a, b) - binomtest(int((a & ~b).sum()), int((a ^ b).sum())).pvalue) < 1e-9
s = r.integers(0, 9, 400); assert abs(exp.auroc(s, a) - roc_auc_score(a, s)) < 1e-12

# batched generation == the repo's one-at-a-time Generator, including the shipped repetition penalty
g = repo_gen.Generator.__new__(repo_gen.Generator); g.tok, g.model, g.max_new_tokens = tok, model, 24
Q = [("Who?", None), ("Which river crosses City1?", "River1 crosses City1. " * 9), ("Was it?", "x " * 40)]
lm = mk("t"); new = lm.generate([lm.prompt(q, c) for q, c in Q], lm.default_penalty, bs=3)
for (q, c), n_ in zip(Q, new):
    ans, conf = g.generate(q, c); assert ans == n_["answer"] and abs(conf - n_["conf"]) < 1e-4, (ans, n_)
off = lm.generate([lm.prompt(q, c) for q, c in Q], 1.0, bs=3)
assert off != new, "repetition penalty should matter under greedy decoding"
one = [lm.yesno([lm.prompt(q, c)])[0] for q, c in Q]; assert np.allclose(one, lm.yesno([lm.prompt(q, c) for q, c in Q]), atol=1e-4)

# a second copy of the model gives the same answers
lm.replicate(["cpu"]); many = [lm.prompt(q, c) for q, c in Q] * 5; two = lm.generate(many, 1.0, bs=2); lm.replicas = ()
assert all(a["answer"] == b["answer"] and abs(a["conf"] - b["conf"]) < 1e-4 for a, b in zip(two, off * 5))

# running out of memory splits the batch and changes nothing
real, calls = lm.model.generate, []
def flaky(**k):
    calls.append(len(k["input_ids"]))
    if len(k["input_ids"]) > 1: raise torch.cuda.OutOfMemoryError("test")
    return real(**k)
lm.model.generate = flaky; split = lm.generate([lm.prompt(q, c) for q, c in Q], 1.0, bs=3); del lm.model.generate
assert calls[0] == 3 and all(a["answer"] == b["answer"] and abs(a["conf"] - b["conf"]) < 1e-4 for a, b in zip(split, off))

# the held-out split is locked
try: exp.load_data(1400, 2400, data(1)); raise SystemExit("test split not locked")
except AssertionError: pass

# a useless router must not hurt by more than the slack, a perfect one should help
mem, ret = r.random(2000) < .3, r.random(2000) < .5
u, y = exp.cv_threshold(np.where(mem, .9, .1) + r.random(2000) * .01, mem, ret, "accuracy"); assert y.mean() > ret.mean() + .05
for mode in ("coverage", "accuracy"):
    u, y = exp.cv_threshold(r.random(2000), mem, ret, mode); assert y.mean() > ret.mean() - .03

# end to end, then again from cache
with tempfile.TemporaryDirectory() as d:
    kw = dict(out=d, n=40, bs=8, ds=data(40), encode=encode, make_lm=mk)
    A, P = exp.main(**kw); A2, P2 = exp.main(**kw); assert A == A2 and P == P2
    rep = open(d + "/REPORT.md").read(); assert all(f"Step {k}" in rep for k in ("0:", "0b", "1:", "2:"))
print("ALL TESTS PASSED")
