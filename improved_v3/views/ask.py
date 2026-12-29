"""Ask page: one question, one decision, and the evidence behind it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st

@st.cache_resource(show_spinner="Loading the language model. The first start takes a minute.")
def system():
    from sentence_transformers import SentenceTransformer
    import backends, engine
    from paths import exp, reranker
    lm = backends.load(); m = SentenceTransformer(exp.EMBED); ce = reranker()
    D, folder, match = engine.find_decision(lm.dtype); encode = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return engine.SmartRAG(lm, encode, ce, D), folder, match

@st.cache_resource(show_spinner="Indexing the project passages")
def project(_encode):
    import engine, qa_data
    C = qa_data.load("hotpot", "test", 1000)[1]
    for name in ("nq", "trivia"):
        if os.path.exists(f"{qa_data.CACHE}/{name}_test.json"): C += qa_data.cached_corpus(name, "test")
    C = list(dict.fromkeys(C)); os.makedirs(qa_data.CACHE, exist_ok=True); return engine.Passages(C, _encode, f"{qa_data.CACHE}/passages_{len(C)}.npz")

EXAMPLES = ["Which musician is from Europe, King Diamond or Bob Marley?", "Who wrote the novel Dracula?", "In which year did the band that recorded Parachutes form?", "What did my neighbour eat for breakfast today?"]
WIKI, PROJECT, OWN = "Wikipedia (live)", "Project passages", "My own text"

st.title("Smart-RAG"); st.caption("Answers from memory when that is safe, searches when it is not, and says so when the evidence is not good enough.")
with st.sidebar:
    where = st.radio("Where to search", [WIKI, PROJECT, OWN], help="Project passages are the HotpotQA, Natural Questions and TriviaQA test passages. They only cover the topics of those questions.")
    if where == WIKI: st.caption("The question and the follow-up query are sent to Wikipedia.")
    text = ""
    if where == OWN:
        up = st.file_uploader("Text file", type=["txt", "md"]); text = up.read().decode("utf-8", "ignore") if up else st.text_area("Or paste text", height=180)
    always = st.toggle("Always search", help="Skips the memory shortcut, so you can compare both answers.")
    draw = st.toggle("Show five sampled answers", help="Self-consistency: the question is asked five more times with sampling. Slower.")

def pick(x): st.session_state.q = x
st.session_state.setdefault("q", "")
for c, x in zip(st.columns(len(EXAMPLES)), EXAMPLES): c.button(x, on_click=pick, args=(x,), width="stretch")
with st.form("ask", border=False):
    a, b = st.columns([6, 1], vertical_alignment="bottom"); a.text_input("Your question", key="q", max_chars=400); go = b.form_submit_button("Ask", type="primary", width="stretch")

if go and st.session_state.q.strip():
    import urllib.error
    import engine
    S, folder, match = system()
    if where == OWN and not text.strip(): st.warning("Add a text file or paste some text first."); st.stop()
    with st.status("Working", expanded=False) as box:
        try:
            src = engine.Wikipedia(S.encode) if where == WIKI else project(S.encode) if where == PROJECT else engine.Passages(engine.chunks("Your text", text), S.encode)
            st.session_state.res = S.ask(st.session_state.q, src, draw, always, lambda s: box.update(label=s)) | dict(where=where, folder=folder, match=match, trained=S.D.d["trained_on"]); box.update(label="Done", state="complete")
            st.session_state.setdefault("log", []).append(st.session_state.res)
        except (engine.SearchFailed, urllib.error.URLError, TimeoutError) as e: box.update(label="Wikipedia could not be reached", state="error"); st.error(f"Wikipedia could not be reached ({e}). Choose Project passages, which work offline."); st.stop()
elif go: st.warning("Type a question first.")

if "res" in st.session_state:
    import engine, consistency
    r = st.session_state.res; st.divider(); st.markdown(f"**{engine.safe(r['question'])}**")
    if r["action"] == "abstain":
        st.warning("**I do not have enough information to answer this.**", icon=":material/block:")
        if r["empty"]: st.write(f"The search found no passages at all, so nothing could confirm the memory answer. Its chance of being right is {r['p_memory']:.0%}, and I answer from memory at {r['cutoffs'][0]:.0%} or more. Check the spelling of names.")
        else: st.write(f"I searched and read {len(r['passages'])} passages, but the best answer I found has only a {r['confidence']:.0%} chance of being right. I answer from passages at {r['cutoffs'][1]:.0%} or more.")
        with st.expander("Show the answer I rejected"): st.write(engine.safe(r["rejected"] or "(none)")); st.caption("Treat this as a guess.")
    else: st.success(f"**{engine.safe(r['answer'])}**", icon=":material/check_circle:")
    a, b, c, d = st.columns(4); a.metric("Action", dict(memory="Memory", search="Search", abstain="Abstain")[r["action"]]); b.metric("Chance of being right", f"{r['confidence']:.0%}"); c.metric("Searches", 0 if r["action"] == "memory" else 1 if r.get("empty") else 2); d.metric("Time", f"{r['seconds']:.1f} s")
    for typed, used in (r.get("corrected") or {}).items(): st.info(f"Wikipedia found nothing for \u201c{engine.safe(typed)}\u201d, so I searched for its suggestion \u201c{engine.safe(used)}\u201d.", icon=":material/spellcheck:")
    st.subheader("How it decided"); pm, (tm, ts) = r["p_memory"], r["cutoffs"]
    line = lambda ok: ":green[passed]" if ok else ":orange[not passed]"; past = pm >= tm
    st.markdown(f"1. Memory answer: **{engine.safe(r['memory'] or '(none)')}**. Estimated chance of being right {pm:.0%}, needed {tm:.0%}: {line(past)}." + (" Search was forced by the setting." if past and r["action"] != "memory" else ""))
    if r["p_search"] is not None: st.markdown(f"2. Follow-up search written by the model: *{engine.safe(r['followup'])}*\n3. Answer from the passages: **{engine.safe(r['answer'] or r['rejected'] or '(none)')}**. Estimated chance of being right {r['p_search']:.0%}, needed {ts:.0%}: {line(r['p_search'] >= ts)}.")
    why = engine.reasons(r)
    if why: st.markdown("Main reasons:\n" + "\n".join(f"- {':material/arrow_upward:' if v > 0 else ':material/arrow_downward:'} {s}" for s, v in why))
    if r["samples"]: st.markdown("Five sampled answers: " + ", ".join(f"{engine.safe(x)} ({n})" for x, n in consistency.groups(r["samples"])))
    if r["passages"]:
        st.subheader("Evidence it read")
        for i, p in enumerate(r["passages"], 1):
            with st.expander(f"{i}. {engine.safe(p['title'])}   (relevance {p['score']:+.1f})", expanded=i == 1):
                st.write(engine.safe(p["text"]))
                if p["url"]: st.link_button("Open the article", p["url"])
    if not r["match"]: st.info("The decision model was trained on a different numerical version of the language model, so its percentages are approximate here. Run multi_eval.py on this machine to fix that.")
    st.caption(f"The percentages come from a decision model trained on benchmark questions ({', '.join(r['trained'])}). They are estimates, and less certain for other kinds of questions and for live Wikipedia text.")

if st.session_state.get("log"):
    with st.expander(f"This session ({len(st.session_state.log)} questions)"): st.dataframe([dict(Question=x["question"], Action=x["action"], Answer=x["answer"] or "", Confidence=round(x["confidence"], 2), Seconds=round(x["seconds"], 1), Source=x["where"]) for x in st.session_state.log], hide_index=True)
