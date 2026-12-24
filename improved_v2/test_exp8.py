"""Offline test for the final run: nothing from the test split is touched before the lock file exists."""
import copy, json, os, tempfile
import numpy as np, torch
from test_exp import mk, encode, exp, data
import exp5, exp8

W = lambda t: set(exp.Retrieval.tok(t)); ce = lambda Z: [len({w for w in W(a) & W(b) if w[-1].isdigit()}) for a, b in Z]
rows = data(700); dev, held = rows[:420], rows[420:]
import zlib
GOLD = {x["question"]: x["answer"] for x in rows}
u = lambda *a: (zlib.crc32("|".join(map(str, a)).encode()) % 10007) / 10007          # repeatable random numbers

class Fake:
    """Right more often with evidence, more confident when right, and better after fine-tuning."""
    torch, dtype, dev, default_penalty = torch, "float32", "cpu", 1.1
    def __init__(self, m): self.name, self.model, self.replicas = m, "base", ()
    def replicate(self, devices=None): self.replicas = ("base",)
    tok = mk("x").tok; prompt = exp.LM.prompt
    def generate(self, P, pen, bs=16, max_new=24):
        out = []
        for p in P:
            q = next((q for q in GOLD if q in p), ""); ev = GOLD[q] in p.split(q)[0] or f"City{q.split('Person')[1].split()[0].rstrip('?')}:" in p
            if "search queries" in p: out.append(dict(answer="City" + q.split("Person")[1].split()[0].rstrip("?"), conf=.9)); continue
            pr = (.75 if ev else .2) + (.15 if self.model == "ft" else 0) if "Context:" in p else .25; good = u(q, ev, "Context:" in p, self.model) < pr
            told = "insufficient" in p and u(q, "t", ev) < (.1 if ev else .85)
            out.append(dict(answer="insufficient information" if told else GOLD[q] if good else "Nothing", conf=min(.99, .35 * u(q, ev, "c") + (.6 if good else .25))))
        return out
    def yesno(self, P, bs=16): return [.3 + .5 * u(p) for p in P]
fake = lambda m: Fake(m)
attach = lambda m: "ft"

with tempfile.TemporaryDirectory() as d:
    class Guard(list):                                    # fails if the test rows are read before the choices are locked
        def __iter__(self):
            assert os.path.exists(d + "/final_lock.json"), "test split read before the lock"; return super().__iter__()
    kw = dict(out=d, bs=8, encode=encode, make_lm=fake, ce=ce, attach=attach, devices=["cpu"], sizes=(400, 820))
    lock, D, T, S = exp8.main(ds=dict(dev=dev, test=Guard(held), studied=20), **kw)
    n = len(D["original 3B"]["g"]) // 2; assert n == 400 and lock["calibration"] == 400           # studied questions are excluded
    assert len(T["fine-tuned 3B"]["g"]) == 560 and not all(x["answer"] == y["answer"] for x, y in zip(T["original 3B"]["info"]["mem"], T["fine-tuned 3B"]["info"]["mem"]))
    rep = open(d + "/REPORT_final.md").read(); print(rep); assert rep.index("Locked before") < rep.index("Held-out results") and rep.count("(final)") == 1
    v = {k: exp8.exp6.value(x, A["cm"], c).mean() for k, (A, x, c) in S.items()}; f = lock["reader"]
    assert f == "fine-tuned 3B" and v[f + ": learned decision"] > v[f + ": always search, always answer"] + .1 and v[f + ": learned decision"] > v[f + ": told it may abstain"]
    x = S[f + ": learned decision"][1]; assert (x[280:] == 2).mean() > (x[:280] == 2).mean() + .3        # abstains mainly when evidence is missing
    # test labels cannot influence the locked choices
    other = [dict(x, answer="zzz") for x in held]; before = open(d + "/final_lock.json").read()
    exp8.main(ds=dict(dev=dev, test=other, studied=20), **kw); assert open(d + "/final_lock.json").read() == before

# rehearsal never asks for test rows
real, asked = exp8.load_split, []
exp8.load_split = lambda lo, hi, final, ds=None: (asked.append((lo, hi, final)), real(lo, hi, final, ds))[1]
with tempfile.TemporaryDirectory() as d:
    exp8.main(out=d, rehearse=True, bs=8, encode=encode, make_lm=fake, ce=ce, attach=attach, devices=["cpu"], ds=dict(dev=dev, test=held, studied=20)); assert asked == [(800, 1000, False)]
    assert "REHEARSAL" in open(d + "/REPORT_final_rehearse.md").read()

# adapter lookup: folder, zip, wrong round, nothing
import zipfile
def put(d, n):
    os.makedirs(d); json.dump({}, open(d + "/adapter_config.json", "w")); open(d + "/adapter_model.safetensors", "w").write("x"); json.dump(dict(steps=n), open(d + "/train.json", "w"))
def fails(root, work):
    try: exp8.find_adapter(root, work)
    except SystemExit: return True
with tempfile.TemporaryDirectory() as d:
    os.makedirs(d + "/in"); assert fails(d + "/in", d + "/w")
    put(d + "/in/notebooks/me/r1/results_v2/lora_3B_a", 2802); assert fails(d + "/in", d + "/w")
    put(d + "/z/results_v2/lora_3B_b", 7328); os.makedirs(d + "/in/data")
    with zipfile.ZipFile(d + "/in/data/memory2_adapter.zip", "w") as z:
        for f in os.listdir(d + "/z/results_v2/lora_3B_b"): z.write(f"{d}/z/results_v2/lora_3B_b/{f}", f"results_v2/lora_3B_b/{f}")
    assert exp8.find_adapter(d + "/in", d + "/w").endswith("lora_3B_b")
    put(d + "/in/any-name/lora_3B_c", 7328); assert exp8.find_adapter(d + "/in", d + "/w2").endswith("lora_3B_c")
print("FINAL TESTS PASSED")
