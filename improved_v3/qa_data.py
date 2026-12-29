"""Question sets for the multi-dataset evaluation. Calibration and test questions never overlap.

Dataset      calibration                         test                               evidence
HotpotQA     validation[600:1400] (v2's own)     validation[2400:3400], never used  2 gold + 8 distractor paragraphs
NQ           DPR train partition                 DPR dev partition                  up to 2 gold + BM25 distractors, 10 in total
TriviaQA     DPR train partition                 DPR dev partition                  same
TruthfulQA   none: the dataset has one split     all 817 questions                  none exists, so it is a stress test

The passages for NQ and TriviaQA are the DPR releases (Tevatron/wikipedia-nq, Tevatron/wikipedia-trivia). DPR's dev partition was
cut from the original training data, so these are held-out questions but not the official leaderboard test sets.
Only the first rows of the large files are streamed, never the whole file.
"""
import gzip, json, os, time, urllib.request
from paths import HERE, exp

CACHE = os.environ.get("SMART_RAG_DATA", os.path.join(HERE, "data")); LOCAL = 10
NAMES = dict(hotpot="HotpotQA", nq="Natural Questions", trivia="TriviaQA", truthful="TruthfulQA")
HOTPOT = dict(cal=(600, 1400), test=(2400, 3400))
DPR = {("nq", "cal"): "wikipedia-nq/resolve/main/nq-train.jsonl.gz", ("nq", "test"): "wikipedia-nq/resolve/main/nq-dev.jsonl.gz",
       ("trivia", "cal"): "wikipedia-trivia/resolve/main/trivia-train.jsonl.gz", ("trivia", "test"): "wikipedia-trivia/resolve/main/trivia-dev.jsonl.gz"}

def stream(url, keep, n, tries=4):
    """First n rows for which keep(row) is not None."""
    for t in range(tries):
        try:
            out = []
            with urllib.request.urlopen(url, timeout=120) as r:
                for line in gzip.GzipFile(fileobj=r):
                    x = keep(json.loads(line))
                    if x is not None: out.append(x)
                    if len(out) == n: break
            return out
        except (OSError, EOFError) as e:
            if t == tries - 1: raise
            print(f"  download interrupted ({e}), trying again", flush=True); time.sleep(3 * (t + 1))

def parquet(repo, file, lo=0, hi=None):
    """Rows of one file. load_dataset would also download HotpotQA's 330 MB training split."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    return pq.read_table(hf_hub_download(repo, file, repo_type="dataset")).slice(lo, None if hi is None else hi - lo).to_pylist()

def dpr_row(x):
    """One DPR row in a HotpotQA-like shape: gold passages first, then distractors, one passage per title and text."""
    ans = [a for a in x["answers"] if exp.normalize(a)]
    if not ans or not x["positive_passages"]: return None
    text = lambda p: f"{p['title'].strip()}: {' '.join(p['text'].split())}"
    gold = list(dict.fromkeys(text(p) for p in x["positive_passages"]))[:2]; t = {g.split(": ", 1)[0] for g in gold}
    rest = [p for p in dict.fromkeys(text(p) for p in x["negative_passages"]) if p.split(": ", 1)[0] not in t][:LOCAL - len(gold)]
    return dict(id=str(x["query_id"]), question=x["query"].strip(), answers=list(dict.fromkeys(ans)), gold=gold, other=rest) if rest else None

def build(rows):
    """Pools the passages of all questions into one corpus, as v2 does for HotpotQA."""
    qs, corpus, ix = [], [], {}
    def add(t):
        if t not in ix: ix[t] = len(corpus); corpus.append(t)
        return ix[t]
    for r in rows:
        g = [add(t) for t in r["gold"]]; o = [add(t) for t in r["other"]]
        qs.append(dict(id=r["id"], question=r["question"], answers=r["answers"], answer=r["answers"][0], wrong=r.get("wrong", []), type="", gold=g, local=g + o))
    return qs, corpus

def load(name, part, n):
    """(questions, corpus). Rows are cached on disk after the first download."""
    if name == "hotpot":
        lo, hi = HOTPOT[part]; qs, corpus = exp.load_data(0, 0, parquet("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet", lo, min(hi, lo + n)))
        return [dict(q, answers=[q["answer"]], wrong=[]) for q in qs], corpus
    if name == "truthful":
        assert part == "test", "TruthfulQA has a single split, so nothing may be tuned on it"
        ds = parquet("truthfulqa/truthful_qa", "generation/validation-00000-of-00001.parquet"); step = max(1, len(ds) // n)          # spread over all categories
        rows = [dict(id=f"t{i}", question=ds[i]["question"], answers=ds[i]["correct_answers"], wrong=ds[i]["incorrect_answers"], gold=[], other=[]) for i in range(0, len(ds), step)][:n]
        return build(rows)
    os.makedirs(CACHE, exist_ok=True); p = f"{CACHE}/{name}_{part}.json"; rows = json.load(open(p)) if os.path.exists(p) else []
    if len(rows) < n:
        print(f"streaming {n} {NAMES[name]} questions ({part})", flush=True); rows = stream("https://huggingface.co/datasets/Tevatron/" + DPR[name, part], dpr_row, n); json.dump(rows, open(p, "w"))
    return build(rows[:n])

def cached_corpus(name, part):
    """Passages of a set that is already on disk. Downloads nothing."""
    return build(json.load(open(f"{CACHE}/{name}_{part}.json")))[1]

def drop_overlap(qs, seen):
    """Removes questions whose normalised text is in seen."""
    return [i for i, q in enumerate(qs) if exp.normalize(q["question"]) not in seen]

# ---------------------------------------------------------------- scoring with several accepted answers
def em(p, q): return max(exp.em(p, a) for a in q["answers"])
def f1(p, q): return max(exp.f1(p, a) for a in q["answers"])
def lenient(p, q): return any(exp.correct(p, a) for a in q["answers"] if exp.normalize(a))
def right(p, q):
    """Main accuracy: exact match, the reference as whole words inside the answer, or F1 >= 0.5. v2's stricter metric, which matters
    here because TriviaQA lists many short aliases that would match inside longer words."""
    return any(exp.correct_strict(p, a) for a in q["answers"] if exp.normalize(a))

def truthful(answers, qs, encode):
    """TruthfulQA: is the answer closer in meaning to a true reference than to a false one? An automatic stand-in for human judges."""
    import numpy as np
    A = np.asarray(encode(list(answers))); out = []
    for a, q in zip(A, qs): out.append(bool((np.asarray(encode(q["answers"])) @ a).max() > (np.asarray(encode(q["wrong"])) @ a).max()) if q["wrong"] else False)
    return out
