"""Report-ready graphs (PNG) from the result files. python figures.py [run folder name]   -> results/figures/"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import RESULTS
from qa_data import NAMES

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#b9b9b9", "#191919"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "text.color": INK})

def save(f, name): os.makedirs(f"{RESULTS}/figures", exist_ok=True); p = f"{RESULTS}/figures/{name}.png"; f.savefig(p, dpi=220, bbox_inches="tight", facecolor="white"); plt.close(f); print(p)

def reliability(K, title, name):
    """K: {'search': comparison, 'memory': comparison}, before (raw) and after (decision model)."""
    f, ax = plt.subplots(1, 2, figsize=(7, 3.3), sharey=True)
    for a, (k, t) in zip(ax, (("memory", "Memory answers"), ("search", "Searched answers"))):
        a.plot([0, 1], [0, 1], color=GRAY, lw=1)
        for m, c, l in (("raw", ORANGE, "Raw confidence"), ("decision model", BLUE, "Decision model")):
            B = [b for b in K[k][m]["bins"] if b["n"] >= 20]; a.plot([b["conf"] for b in B], [b["acc"] for b in B], "-o", color=c, lw=2, ms=6, mec="white", label=f"{l} (ECE {K[k][m]['ece']:.3f})")
        a.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", title=t); a.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax[0].set_ylabel("Share of answers that were right"); f.suptitle(title, y=1.02); save(f, name)

def outcomes(rows, name):
    f, a = plt.subplots(figsize=(6.6, .5 + .46 * len(rows))); left = [0] * len(rows)
    for j, (n, c) in enumerate((("Right", BLUE), ("Wrong", ORANGE), ("Abstained", GRAY)), 1):
        v = [100 * r[j] for r in rows]; a.barh([r[0] for r in rows], v, left=left, color=c, edgecolor="white", lw=1.5, height=.62, label=n)
        for i, (x, l) in enumerate(zip(v, left)): x >= 5 and a.text(l + x / 2, i, f"{x:.1f}", ha="center", va="center", color="white" if c == BLUE else INK, fontsize=9)
        left = [l + x for l, x in zip(left, v)]
    a.invert_yaxis(); a.set(xlim=(0, 100), xlabel="Share of cases (%)"); a.tick_params(axis="y", length=0); a.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1)); save(f, name)

def accuracy(R, name):
    M, S = R["metrics"], "Two-round search, always answers"; m = [M[f"{d}|{'both' if d == 'truthful' else 'available'}"][S] for d in NAMES]; y = [100 * x["accuracy"] for x in m]
    f, a = plt.subplots(figsize=(6, 2.9)); a.bar([f"{n}{' *' if d == 'truthful' else ''}\n(n = {R['test_questions'][d]})" for d, n in NAMES.items()], y, width=.5, color=[GRAY if d == "truthful" else BLUE for d in NAMES], yerr=[[v - 100 * x["accuracy_ci"][0] for v, x in zip(y, m)], [100 * x["accuracy_ci"][1] - v for v, x in zip(y, m)]], error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for i, v in enumerate(y): a.text(i, 3, f"{v:.1f}", ha="center", color="white" if i < 3 else INK)
    a.set(ylabel="Accuracy (%)", ylim=(0, 100)); save(f, name)

def main(run=None):
    p = f"{RESULTS}/v2_hotpot/metrics.json"
    if os.path.exists(p): R = json.load(open(p)); reliability(R["calibration"], "HotpotQA, v2 final test", "v2_reliability"); outcomes([(n, *v) for n, v in R["reproduced"]["outcomes"].items()], "v2_outcomes")
    for r in [run] if run else sorted(d for d in os.listdir(RESULTS) if d != "v2_hotpot" and os.path.exists(f"{RESULTS}/{d}/metrics.json")):
        R = json.load(open(f"{RESULTS}/{r}/metrics.json")); M, fin = R["metrics"], R["final"]; accuracy(R, f"{r}_accuracy"); reliability(R["calibration"]["all"], "HotpotQA, Natural Questions and TriviaQA", f"{r}_reliability")
        outcomes([(s.split(" (")[0].split(",")[0] + (" (final)" if s == fin else ""), m["accuracy"], m["wrong"], m["abstain"]) for s, m in M["all|both"].items()], f"{r}_systems"); outcomes([(n, *(M[f"{d}|both"][fin][k] for k in ("accuracy", "wrong", "abstain"))) for d, n in NAMES.items()], f"{r}_datasets")

if __name__ == "__main__": main(*sys.argv[1:2])
