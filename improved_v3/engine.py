"""The live system: one question in, one decision out, with everything needed to explain it.

It calls the same pipeline functions as the experiments. The search only runs when the memory answer is not trusted.
"""
import glob, json, os, re, time, urllib.error, urllib.parse, urllib.request
import numpy as np
import consistency, pipeline
from decision import Decision
from paths import RESULTS, V2, exp, exp3

AGENT = "SmartRAG-student-demo/1.0"

def safe(t):
    """Text from models and web pages, with Markdown switched off."""
    return re.sub(r"([\\`*_{}\[\]<>()#+!|$~:-])", r"\\\1", str(t))

def chunks(title, text, words=100):
    """Passages of about 100 words that start and end at sentence boundaries where possible."""
    out, cur = [], []
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        w = s.split()
        while w:
            if cur and len(cur) + len(w) > words: out.append(cur); cur = []
            cur += w[:words]; w = w[words:]
    if cur: out.append(cur)
    return [f"{title}: {' '.join(c)}" for c in out]

class Passages(exp.Retrieval):
    """A fixed collection: the project's own corpus, or text the user supplies."""
    def __init__(self, corpus, encode, cache=None):
        if cache and os.path.exists(cache):
            z = np.load(cache)["emb"]
            if len(z) == len(corpus): real = encode; encode = lambda x: z if x is corpus else real(x)
        super().__init__(corpus, encode)
        if cache and not os.path.exists(cache): np.savez_compressed(cache, emb=self.emb.astype(np.float32))

class Wikipedia:
    """Searches live Wikipedia. Each round fetches the best articles for its query and ranks their passages with the usual hybrid search."""
    def __init__(self, encode, articles=6, full=2, keep=40, fetch=None):
        self.encode, self.n, self.full, self.keep, self.corpus, self.url, self.R, self.read, self.fetch = encode, articles, full, keep, [], {}, None, set(), fetch or self._fetch; self.corrected = {}

    @staticmethod
    def _get(tries=3, part="pages", **k):
        r = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(dict(k, action="query", format="json", maxlag=5)), headers={"User-Agent": AGENT})
        for t in range(tries):
            wait = 2 * (t + 1)
            try:
                d = json.load(urllib.request.urlopen(r, timeout=20))
                if "error" not in d: return d.get("query", {}).get(part, {})
                why = d["error"].get("code", "unknown")             # Wikipedia reports "busy" as an ordinary reply: it must not look like an empty search
                if why not in ("maxlag", "ratelimited") and "busy" not in why: break
            except urllib.error.HTTPError as e:                     # asked to slow down: wait as long as the server says, then try again
                why, after = f"HTTP {e.code}", e.headers.get("Retry-After") or ""
                if after.isdigit(): wait = max(1, int(after))
                if e.code not in (429, 503) or wait > 20: break
            if t < tries - 1: time.sleep(wait)
        raise SearchFailed(f"Wikipedia did not answer the search ({why}). Try again in a minute.")

    def _fetch(self, q):
        """One request for the opening section of every article found, then the full text of the best two. At most three requests, or five when nothing is found and Wikipedia suggests another spelling."""
        search = lambda x: sorted(self._get(generator="search", gsrsearch=x[:280], gsrlimit=self.n, prop="extracts", explaintext=1, exintro=1, exlimit="max").values(), key=lambda p: p["index"])
        P, out = search(q), []
        if not P:                                                   # often a spelling mistake: one unknown word gives zero results
            better = self._get(part="searchinfo", list="search", srsearch=q[:280], srlimit=1, srinfo="suggestion").get("suggestion")
            if better: P = search(better)
            if P: self.corrected[q] = better
        for i, p in enumerate(P):
            t = p.get("extract") or ""
            if i < self.full and p["title"] not in self.read: self.read.add(p["title"]); t = next(iter(self._get(prop="extracts", explaintext=1, pageids=p["pageid"]).values())).get("extract") or t
            out.append((p["title"], re.sub(r"\n=+[^=\n]+=+\n", "\n", t)))
        return out

    def top(self, qs, k=4, hybrid=True, **_):
        for q in qs:
            for title, text in self.fetch(q["question"]):
                self.url[title] = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")); have = set(self.corpus); self.corpus.extend(c for c in chunks(title, text)[:self.keep] if c not in have)
        if not self.corpus: raise NothingFound
        self.R = exp.Retrieval(self.corpus, self.encode); return self.R.top(qs, k=k, hybrid=hybrid)
    def support(self, answers, hits): return self.R.support(answers, hits)

class NothingFound(Exception): pass
class SearchFailed(Exception): pass          # the search itself broke; this is not an abstention

def find_decision(dtype, root=RESULTS):
    """The decision model must be trained on the signals of the same model version. Returns (model, folder, exact match?)."""
    best = []
    for p in glob.glob(f"{root}/*/decision.json"):
        d = Decision.load(p); best.append((d.d.get("dtype") == dtype, len(d.d.get("trained_on", [])), d.d["cases"], p, d))
    if not best: raise FileNotFoundError("No decision.json in improved_v3/results. Run replay_v2.py or multi_eval.py first.")
    m = max(best, key=lambda x: x[:3]); return m[4], os.path.basename(os.path.dirname(m[3])), m[0]

class SmartRAG:
    def __init__(self, lm, encode, ce, decision): self.lm, self.encode, self.ce, self.D = lm, encode, ce, decision

    def ask(self, q, source, sample=False, always_search=False, step=lambda s: None):
        """action: memory, search or abstain. sample: also draw 5 answers for display when the decision model does not need them."""
        q = " ".join(q.split()); assert q, "empty question"; D, sc, t0 = self.D, self.D.sc, time.time(); step("Answering from memory")
        m = pipeline.memory(self.lm, [q], sc or sample, 5)[0]; pm = float(D.p_memory([m["x"][:len(D.d["memory"]["coef"])]])[0]); times = dict(memory=time.time() - t0)
        out = dict(question=q, memory=m["answer"], memory_conf=m["conf"], p_memory=pm, p_search=None, cutoffs=D.cut, passages=[], followup=None, samples=m["samples"], times=times, effects=D.effect("memory", m["x"][:len(D.d["memory"]["coef"])]))
        if pm >= D.cut[0] and not always_search: return out | dict(action="memory", answer=m["answer"], confidence=pm, seconds=time.time() - t0)
        step("Searching, in two rounds"); t = time.time()
        try: f = pipeline.two_round(self.lm, source, self.ce, [q], None, 5)[0]
        except NothingFound: return out | dict(action="abstain", answer=None, confidence=pm, rejected=m["answer"], empty=True, seconds=time.time() - t0)
        times["search"] = time.time() - t; step("Reading the passages and checking the evidence"); t = time.time()
        r = pipeline.read(self.lm, source, [q], [f], [m], sc or sample, 5)[0]; times["read"] = time.time() - t; x = r["x"][:len(D.d["search"]["coef"])]; ps = float(D.p_search([x])[0]); url = getattr(source, "url", {}); P = []
        for i in f["hits"]: a, b = source.corpus[i].split(": ", 1); P.append(dict(title=a, text=b, score=f["scores"][i], url=url.get(a)))
        good = ps >= D.cut[1]
        return out | dict(action="search" if good else "abstain", answer=r["answer"] if good else None, rejected=None if good else r["answer"], confidence=ps, p_search=ps, search_conf=r["conf"], support=r["support"], enough=r["judge"], quits=r["quits"],
                          told=r["told"], passages=P, followup=f["followup"], samples=r["samples"], effects=D.effect("search", x), empty=False, corrected=dict(getattr(source, "corrected", {})), seconds=time.time() - t0)

SAY = {"answer confidence": ("The model was sure of its wording", "The model was unsure of its wording"), "answer-evidence similarity": ("The answer is close to the passages", "The answer is not close to the passages"),
       "passages are sufficient": ("The model judged the passages sufficient", "The model judged the passages insufficient"), "best reranker score": ("A passage matches the question well", "No passage matches the question well"),
       "agrees with memory": ("The memory answer is the same", "The memory answer is different"), "abstains when allowed": ("The model still answered when allowed to abstain", "The model abstained when allowed to"),
       "repeats answer when allowed to abstain": ("It repeated the same answer when asked again", "It did not repeat the answer when asked again"), "confidence when allowed to abstain": ("It was sure when asked again", "It was unsure when asked again"),
       "yes/no question": ("Question type (yes/no or open)", "Question type (yes/no or open)"), "answer self-consistency": ("Five sampled answers agree", "Five sampled answers disagree"),
       "memory self-consistency": ("Five sampled answers agree", "Five sampled answers disagree"), "memory confidence": ("The model was sure of its memory", "The model was unsure of its memory")}

def reasons(res, n=4):
    """[(sentence, log-odds)], strongest first. The sentence follows the direction of the effect."""
    e = sorted(res["effects"].items(), key=lambda x: -abs(x[1])); return [(SAY[k][0 if v > 0 else 1], v) for k, v in e if abs(v) >= .05][:n]
