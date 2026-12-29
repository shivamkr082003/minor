"""Dashboard: every number is read from the result files of a finished run. Nothing is typed in by hand."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from paths import RESULTS, ROOT
from qa_data import NAMES

BLUE, ORANGE, AQUA, GRAY, INK, GRID = "#257de0", "#f47230", "#00b894", "#b9b9b9", "#191919", "#ececec"
SHORT = {"Conventional RAG (one dense search, always answers)": "Conventional RAG", "Two-round search, always answers": "Two-round search, always answers", "Original Smart-RAG rule (0.80 / 0.45)": "Original Smart-RAG rule", "Prompted to abstain": "Prompted to abstain",
         "Learned decision": "Learned decision", "Learned decision + self-consistency": "Learned + self-consistency", "Learned on HotpotQA only": "Learned on HotpotQA only"}
read = st.cache_data(lambda p, t: json.load(open(p)))
load = lambda p: read(p, os.path.getmtime(p))
pct = lambda v: "n/a" if v is None else f"{v:.1%}"

def style(f, h=340, x=None, y=None, legend=True):
    f.update_layout(height=h, margin=dict(l=8, r=8, t=30, b=8), font=dict(color=INK, size=13), plot_bgcolor="white", paper_bgcolor="white", showlegend=legend, legend=dict(orientation="h", y=1.12, x=0), bargap=.38, barcornerradius=4, hoverlabel=dict(bgcolor="white"))
    f.update_xaxes(title=x, gridcolor=GRID, zeroline=False, automargin=True); f.update_yaxes(title=y, gridcolor=GRID, zeroline=False, automargin=True, ticksuffix=" "); return f
def show(f, df, key, digits=3):
    st.plotly_chart(f, width="stretch", key=key, theme=None, config=dict(displayModeBar=False))
    with st.expander("Table"): st.dataframe(df.round(digits), hide_index=True, width="stretch")
def outcomes(rows, key):
    """rows: [(label, right, wrong, abstained)]"""
    f = go.Figure()
    for j, (n, c) in enumerate((("Right", BLUE), ("Wrong", ORANGE), ("Abstained", GRAY)), 1):
        f.add_bar(name=n, orientation="h", y=[r[0] for r in rows], x=[r[j] for r in rows], marker=dict(color=c, line=dict(color="white", width=2)), text=[f"{r[j]:.0%}" if r[j] >= .05 else "" for r in rows], textposition="inside", insidetextanchor="middle", textangle=0, textfont=dict(color=INK if c != BLUE else "white"), hovertemplate="%{y}<br>" + n + ": %{x:.1%}<extra></extra>")
    f.update_layout(barmode="stack"); style(f, 110 + 44 * len(rows)); f.update_xaxes(tickformat=".0%", range=[0, 1]); f.update_yaxes(autorange="reversed", showgrid=False); show(f, pd.DataFrame(rows, columns=["", "Right", "Wrong", "Abstained"]), key)
def reliability(series, key):
    f = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GRAY, width=1), name="Perfect calibration", hoverinfo="skip"))
    for (n, bins), c in zip(series, (ORANGE, BLUE, AQUA)): f.add_scatter(x=[b["conf"] for b in bins], y=[b["acc"] for b in bins], customdata=[b["n"] for b in bins], mode="lines+markers", name=n, line=dict(color=c, width=2), marker=dict(size=9, line=dict(color="white", width=2)), hovertemplate=n + "<br>confidence %{x:.2f}<br>right %{y:.1%}<br>%{customdata} answers<extra></extra>")
    style(f, 400, "Confidence", "Share of answers that were right"); f.update_xaxes(range=[0, 1.01]); f.update_yaxes(range=[0, 1.01], tickformat=".0%"); show(f, pd.DataFrame([dict(Series=n, Confidence=b["conf"], Right=b["acc"], Answers=b["n"]) for n, B in series for b in B]), key)

st.title("Results dashboard")
runs = {os.path.basename(os.path.dirname(p)): load(p) for p in sorted(glob.glob(f"{RESULTS}/*/metrics.json"))}; multi = {k: v for k, v in runs.items() if "metrics" in v}
multi = dict(sorted(multi.items(), key=lambda x: -sum(x[1]["test_questions"].values()))); tabs = st.tabs(["Project progress", "Across datasets", "Systems compared", "Calibration", "Self-consistency", "Every decision"])

with tabs[0]:
    p = f"{ROOT}/improved_v2/results/final_test/final_rows.json"; old = json.load(open(f"{ROOT}/results/summary.json")) if os.path.exists(f"{ROOT}/results/summary.json") else None; v2 = runs.get("v2_hotpot")
    st.write("HotpotQA results of the first two versions. The 2,000 cases are 1,000 held-out questions, each asked with its evidence available and with it removed.")
    if v2:
        k = v2["reproduced"]; a, b, c, d = st.columns(4); a.metric("Accuracy with search", pct(k["search_accuracy"]), f"{100 * (k['search_accuracy'] - k['baseline_accuracy']):+.1f} points vs 0.5B baseline"); b.metric("Wrong answers, 2,000 cases", pct(k["wrong"]), f"{100 * (k['wrong'] - k['original_rule_wrong']):+.1f} points vs original rule", delta_color="inverse")
        c.metric("Right when it answers", pct(k["accuracy_answered"])); d.metric("Abstains, no evidence", pct(k["abstain_removed"])); st.markdown("**Outcome of each decision rule (3B model, 2,000 cases)**"); outcomes([(n, *v) for n, v in k["outcomes"].items()], "v2out")
    if old: st.markdown("**First version (0.5B model, 10,000 training-split questions)**"); outcomes([(n, old[s]["accuracy"], old[s]["hallucination_rate"], old[s]["abstain_rate"]) for n, s in (("Baseline RAG", "baseline"), ("Smart-RAG", "smart"))], "v1out")
    st.caption("A wrong answer here means a confident reply that does not match the reference. It is the project's measure of hallucination. It also counts misread passages and correct answers worded differently.")

if not multi:
    for t in tabs[1:3] + tabs[4:]: t.info("No multi-dataset run yet. Run multi_eval.py or add the Kaggle output to improved_v3/results.")
else:
    with st.sidebar:
        run = st.selectbox("Multi-dataset run", list(multi)); R = multi[run]; q = R["test_questions"]; small = min(q.values()) < 500; st.caption(f"{R['model']}, {R['dtype']}. Test questions: " + ", ".join(f"{NAMES[d]} {n}" for d, n in q.items()) + ".")
        if small: st.warning("Small run. Differences of a few points can be chance.")
    M, fin = R["metrics"], R["final"]; ALL = "Three datasets"; label = {"all": ALL, **NAMES}
    with tabs[1]:
        S2 = "Two-round search, always answers"; ds = list(NAMES); rows = [(d, M[f"{d}|{'both' if d == 'truthful' else 'available'}"][S2]) for d in ds]; st.markdown("**Accuracy after a two-round search, evidence available, with 95% confidence intervals**")
        f = go.Figure(go.Bar(x=[NAMES[d] + (" *" if d == "truthful" else "") for d, _ in rows], y=[m["accuracy"] for _, m in rows], width=.45, marker_color=[GRAY if d == "truthful" else BLUE for d, _ in rows], error_y=dict(type="data", symmetric=False, array=[m["accuracy_ci"][1] - m["accuracy"] for _, m in rows], arrayminus=[m["accuracy"] - m["accuracy_ci"][0] for _, m in rows], color=INK, thickness=1.2), text=[f"{m['accuracy']:.1%}" for _, m in rows], textposition="inside", insidetextanchor="start", hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        style(f, 340, legend=False); f.update_yaxes(tickformat=".0%", range=[0, 1]); show(f, pd.DataFrame([dict(Dataset=NAMES[d], Questions=q[d], Accuracy=m["accuracy"], EM=None if d == "truthful" else m["em"], F1=None if d == "truthful" else m["f1"]) for d, m in rows]), "acc")
        st.caption("* TruthfulQA has no passages to find, and its accuracy is an automatic similarity estimate of truthfulness. The estimate is rough (it judged about three in four known references correctly) and is not comparable with the other bars.")
        st.markdown(f"**What the final system does on each dataset** ({SHORT[fin].lower()})"); outcomes([(NAMES[d], *(M[f"{d}|both"][fin][k] for k in ("accuracy", "wrong", "abstain"))) for d in ds], "dsout")
        st.markdown("**Where its answers come from**"); f = go.Figure()
        for n, k, c in (("From memory", "memory", AQUA), ("After a search", "search", BLUE)): f.add_bar(name=n, orientation="h", y=[NAMES[d] for d in ds], x=[M[f"{d}|both"][fin][k] for d in ds], marker_color=c, text=[pct(M[f"{d}|both"][fin][k]) for d in ds], textposition="outside", hovertemplate="%{y}<br>" + n + ": %{x:.1%}<extra></extra>")
        f.update_layout(barmode="group"); style(f, 320); f.update_xaxes(tickformat=".0%", range=[0, 1]); f.update_yaxes(autorange="reversed", showgrid=False); show(f, pd.DataFrame([dict(Dataset=NAMES[d], Memory=M[f"{d}|both"][fin]["memory"], Search=M[f"{d}|both"][fin]["search"]) for d in ds]), "route")
    with tabs[2]:
        d = st.segmented_control("Dataset", list(label), format_func=label.get, default="all", key="sysd") or "all"; m = M[f"{d}|both"]; order = sorted(m, key=lambda s: s == fin); base = m["Conventional RAG (one dense search, always answers)"]; x = m[fin]; a, b, c, e = st.columns(4)
        a.metric("Wrong answers", pct(x["wrong"]), f"{100 * (x['wrong'] - base['wrong']):+.1f} points vs conventional RAG", delta_color="inverse"); b.metric("Right answers", pct(x["accuracy"]), f"{100 * (x['accuracy'] - base['accuracy']):+.1f} points vs conventional RAG"); c.metric("Right when it answers", pct(x["accuracy_answered"]), f"{100 * ((x['accuracy_answered'] or 0) - base['accuracy_answered']):+.1f} points vs conventional RAG"); e.metric("Abstains", pct(x["abstain"]))
        outcomes([(SHORT[s] + (" (final)" if s == fin else ""), m[s]["accuracy"], m[s]["wrong"], m[s]["abstain"]) for s in order], "sysout")
        st.markdown("**Change in decision score from choosing the final system** (right +1, wrong −1, abstain 0, search −0.05; 95% intervals)"); X = R["final_vs"][d]; f = go.Figure(go.Scatter(x=[v[0] for v in X.values()], y=[SHORT[s] for s in X], mode="markers", marker=dict(size=10, color=BLUE), error_x=dict(type="data", symmetric=False, array=[v[2] - v[0] for v in X.values()], arrayminus=[v[0] - v[1] for v in X.values()], color=BLUE, thickness=2), hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        f.add_vline(x=0, line=dict(color=INK, width=1)); style(f, 300, "Better with the final system →", legend=False); f.update_yaxes(autorange="reversed"); show(f, pd.DataFrame([dict(Against=SHORT[s], Change=v[0], Low=v[1], High=v[2]) for s, v in X.items()]), "vs")
    with tabs[4]:
        s = R["self_consistency"]; lo, hi = s["ci"]; st.markdown(f"Five extra answers are sampled for each question, and their agreement is a possible extra signal. Rule set in advance: keep it only if it improves the cross-validated decision score on calibration questions with 95% confidence.\n\n**Result: {'kept' if s['kept'] else 'left out'}.** Change {s['diff']:+.4f}, interval {lo:+.4f} to {hi:+.4f}.")
        T = [(ALL, dict(diff=s["diff"], ci=s["ci"]))] + [(NAMES[k], v) for k, v in s["by_dataset"].items()]; f = go.Figure(go.Scatter(x=[v["diff"] for _, v in T], y=[n for n, _ in T], mode="markers", marker=dict(size=10, color=BLUE), error_x=dict(type="data", symmetric=False, array=[v["ci"][1] - v["diff"] for _, v in T], arrayminus=[v["diff"] - v["ci"][0] for _, v in T], color=BLUE, thickness=2), hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
        f.add_vline(x=0, line=dict(color=INK, width=1)); style(f, 260, "Change in decision score with self-consistency (calibration questions)", legend=False); f.update_yaxes(autorange="reversed"); show(f, pd.DataFrame([dict(Dataset=n, Change=v["diff"], Low=v["ci"][0], High=v["ci"][1]) for n, v in T]), "sc", 4)
        w, z = "Learned decision", "Learned decision + self-consistency"; st.markdown("**On the test questions** (reported only, not used for the choice)"); st.dataframe(pd.DataFrame([dict(Dataset=label[k], **{f"{n} {t}": M[f"{k}|both"][sy][c] for n, c in (("Score", "score"), ("Wrong", "wrong"), ("Abstained", "abstain"), ("Right when it answers", "accuracy_answered")) for t, sy in (("without", w), ("with", z))}) for k in label]).round(3), hide_index=True)
    with tabs[5]:
        rows = load(f"{RESULTS}/{run}/rows.json") if os.path.exists(f"{RESULTS}/{run}/rows.json") else []; a, b, c = st.columns(3); D = a.multiselect("Dataset", list(NAMES), format_func=NAMES.get); A = b.multiselect("Action", ["memory", "search", "abstain"]); O = c.multiselect("Outcome", ["Right", "Wrong", "Abstained, had the right answer", "Abstained, had a wrong answer"])
        def out(r): x = r["memory" if r["action"] == "memory" else "search"]["right"]; return ("Right" if x else "Wrong") if r["action"] != "abstain" else "Abstained, had the right answer" if x else "Abstained, had a wrong answer"
        t = pd.DataFrame([dict(Dataset=NAMES[r["dataset"]], Question=r["question"], Evidence=r["evidence"], Action=r["action"], Outcome=out(r), Reference=r["gold"], Memory=r["memory"]["answer"], Searched=r["search"]["answer"], P_memory=r["p_memory"], P_search=r["p_search"]) for r in rows if (not D or r["dataset"] in D) and (not A or r["action"] in A) and (not O or out(r) in O)]); st.caption(f"{len(t)} cases"); st.dataframe(t.round(2), hide_index=True, width="stretch", height=520)

with tabs[3]:
    pool = {k: v["calibration"] for k, v in multi.items()} | ({"HotpotQA, v2 final test (16-bit 3B)": {"hotpot": runs["v2_hotpot"]["calibration"]}} if v2 else {})
    if not pool: st.info("Run replay_v2.py first.")
    else:
        a, b, c = st.columns(3); w = a.selectbox("Run", list(pool)); sets = list(pool[w]); d = b.selectbox("Questions", sets, format_func=lambda x: {"all": "Three datasets", **NAMES}[x]); r = c.radio("Answer", ["search", "memory"], horizontal=True); K = pool[w][d][r]; raw, dm = K["raw"], K["decision model"]
        a, b, c = st.columns(3); a.metric("ECE of the raw confidence", f"{raw['ece']:.3f}", help="Average gap between stated confidence and the real share of right answers. 0 is perfect."); b.metric("ECE of the decision model", f"{dm['ece']:.3f}", f"{dm['ece'] - raw['ece']:+.3f}", delta_color="inverse"); c.metric("Mean raw confidence vs real accuracy", f"{raw['mean_conf']:.0%} vs {raw['accuracy']:.0%}")
        l, g = st.columns(2)
        with l: st.markdown("**Reliability diagram**"); reliability([("Raw token confidence", raw["bins"]), ("Decision model", dm["bins"])], "rel")
        with g:
            st.markdown("**Where the confidence scores lie**"); f = go.Figure(); mid = [f"{i / 10:.1f}–{(i + 1) / 10:.1f}" for i in range(10)]; table = {}
            for n, B, col in (("Raw token confidence", raw["bins"], ORANGE), ("Decision model", dm["bins"], BLUE)): v = {round(x["lo"] * 10): x["n"] for x in B}; y = [v.get(i, 0) / raw["n"] for i in range(10)]; table[n] = y; f.add_bar(name=n, x=mid, y=y, marker_color=col, hovertemplate=n + "<br>%{x}: %{y:.1%} of answers<extra></extra>")
            f.update_layout(barmode="group"); style(f, 400, "Confidence", "Share of answers"); f.update_yaxes(tickformat=".0%"); show(f, pd.DataFrame(dict(Confidence=mid, **table)), "hist")
        st.markdown("**Repair methods, fitted on calibration questions and measured on test questions**"); st.dataframe(pd.DataFrame([dict(Method=k.capitalize(), ECE=v["ece"], Low=v["ece_ci"][0], High=v["ece_ci"][1], Brier=v["brier"], AUROC=v["auroc"]) for k, v in K.items()]).round(3), hide_index=True); st.caption("ECE and Brier: lower is better. AUROC: how well the score ranks right answers above wrong ones. Temperature and Platt scaling barely change it, because they do not reorder the answers.")
