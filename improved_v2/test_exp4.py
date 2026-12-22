"""Offline test for Step 3b."""
import tempfile, torch
from test_exp3 import data as hop, ce, mk, encode, exp
from test_exp import data as mixed, model
import exp4
from transformers import AutoModelForCausalLM

F = exp4.final_answer
assert F("A was born in B.\nAnswer: **Paris**") == ("Paris", True)
assert F("Answer: x\nso\nanswer: yes") == ("yes", True)
assert F("It is Paris.") == ("It is Paris.", False) and F("") == ("", False) and F("hm\nAnswer:") == ("Answer:", False)

for rows in (hop(40), mixed(40)):
    with tempfile.TemporaryDirectory() as d:
        kw = dict(out=d, n=40, bs=8, ds=rows, encode=encode, make_lm=mk, ce=ce)
        V, G = exp4.main(**kw); assert (V, G) == exp4.main(**kw)
        assert len(G) == 9 and all(len(r) == 40 for r in G.values())
        assert all(len(set(h[:4])) == 4 for v in V.values() for h in v)

# the loading arguments used for 7B are accepted by this transformers version
with tempfile.TemporaryDirectory() as d:
    model.save_pretrained(d); m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float16, device_map={"": "cpu"})
    assert next(m.parameters()).dtype == torch.float16
print("STEP 3b TESTS PASSED")
