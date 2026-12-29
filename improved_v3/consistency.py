"""Self-consistency: ask the same question several times with sampling and measure how often the answers agree.

agreement      share of the samples that match the greedy answer (the signal given to the decision model)
groups         the samples clustered by meaning-preserving match, for display
"""
from paths import exp, exp6
from backends import sample                                                  # noqa: F401  (re-exported)

K, TEMP = exp6.K, exp6.TEMP                                                 # 5 samples at temperature 0.7, as tested in v2
agreement = exp6.agree

def groups(answers):
    """[(answer, count)], most common first. Two answers match when they are equal after normalising or share F1 >= 0.5."""
    G = []
    for a in answers:
        for g in G:
            if exp6.same(g[0], a): g[1] += 1; break
        else: G.append([a, 1])
    return sorted(((a or "(empty)", n) for a, n in G), key=lambda x: -x[1])
