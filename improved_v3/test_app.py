"""Offline test of the web app: both pages are rendered with a stand-in model and a stand-in result folder. Takes a few seconds."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
from streamlit.testing.v1 import AppTest
import engine, paths
from qa_data import NAMES
HERE = paths.HERE

base = dict(memory="Paris", memory_conf=.9, p_memory=.8, p_search=.7, cutoffs=(.6, .5), followup="capital of France?", samples=None, times={}, effects={"answer confidence": .8, "agrees with memory": -.4}, search_conf=.9, support=.6, enough=.7, quits=False, told="Paris", empty=False, seconds=1.2,
            passages=[dict(title="France *x*", text="Paris is the capital. <script>", score=3.2, url="https://en.wikipedia.org/wiki/France")])
class Stub:
    encode = staticmethod(lambda x: x)
    class D: d = dict(trained_on=["hotpot"])
    def ask(self, q, src, draw, always, step):
        step("x"); a = "memory" if "mem" in q else "abstain" if "abs" in q else "search"
        return base | dict(question=q, action=a, answer=None if a == "abstain" else "Paris", rejected="Lyon" if a == "abstain" else None, confidence=.3 if a == "abstain" else .8, passages=[] if a == "memory" else base["passages"], p_search=None if a == "memory" else .3 if a == "abstain" else .7, samples=["Paris"] * 5 if draw else None)

real = st.cache_resource
def fake(*a, **k):                                                          # the model loader is replaced, everything else on the page is real
    def deco(f): return (lambda *x: (Stub(), "test", False)) if f.__name__ == "system" else (lambda *x: None) if f.__name__ == "project" else real(*a, **k)(f)
    return deco
st.cache_resource = fake
for q, want in (("mem?", "Memory"), ("find?", "Search"), ("abs?", "Abstain")):
    t = AppTest.from_file(HERE + "/views/ask.py", default_timeout=60).run(); assert not t.exception, t.exception
    t.text_input(key="q").set_value(q); t.button[-1].click().run(); assert not t.exception, t.exception; assert t.metric[0].value == want, t.metric[0].value
    assert bool(t.warning) == (want == "Abstain") and ("do not have enough information" in t.warning[0].value if t.warning else True)
t = AppTest.from_file(HERE + "/views/ask.py", default_timeout=60).run(); t.button[-1].click().run(); assert "Type a question" in t.warning[0].value
st.cache_resource = real

folder = sys.argv[1] if len(sys.argv) > 1 else None                         # optional: render the dashboard on a given results folder
with tempfile.TemporaryDirectory() as empty:
    for root in [empty] + ([folder] if folder else []) + [paths.RESULTS]:
        paths.RESULTS = root; t = AppTest.from_file(HERE + "/views/dashboard.py", default_timeout=60).run(); assert not t.exception, (root, t.exception); print("dashboard ok:", root, len(t.metric), "metrics,", len(t.dataframe), "tables")
print("APP TESTS PASSED")
