"""Language-model backends. Both give the methods the v2 code already uses: prompt, generate, yesno, plus sample.

Torch  : v2's exp.LM, unchanged. 16-bit weights on a CUDA GPU. Used for the full experiments on Kaggle.
MLXLM  : the same Qwen2.5-3B-Instruct in 4-bit on an Apple Silicon Mac. Used for local runs and the app.
The two are different numerical versions of the model, so their results are never mixed.
"""
import copy, math
from concurrent.futures import ThreadPoolExecutor
from paths import exp, exp6

MLX_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"

class MLXLM(exp.LM):
    """4-bit model on Apple Silicon. Greedy decoding and token confidence are defined exactly as in exp.LM."""
    replicas = ()

    def __init__(self, name=MLX_MODEL):
        import mlx.core as mx
        from mlx_lm import load
        self.mx, self.name, self.dtype = mx, name, "mlx-4bit"; mx.set_cache_limit(512 << 20)      # keeps freed buffers from piling up on a laptop
        self.model, self.wrapped = load(name); self.tok = self.wrapped._tokenizer; self.default_penalty = 1.0
        self.stop = [[t] for t in sorted(set(self.wrapped.eos_token_ids))]

    def _run(self, prompts, bs, max_new, sampler=None):
        """Yields (prompt index, token, log-probabilities) for every generated token, stop tokens excluded."""
        from mlx_lm.generate import BatchGenerator
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        ids = [self.tok.encode(prompts[i], add_special_tokens=False) for i in order]
        g = BatchGenerator(self.model, max_tokens=max_new, stop_tokens=self.stop, sampler=sampler, prefill_batch_size=min(bs, 8), completion_batch_size=bs)
        try:
            back = dict(zip(g.insert(ids), order))
            while True:
                r = g.next_generated()
                if not r: break
                for x in r:
                    yield back[x.uid], x.token, x.logprobs, x.finish_reason
        finally: g.close()

    def generate(self, prompts, penalty=1.0, bs=16, max_new=24):
        assert penalty == 1.0, "the MLX backend has no repetition penalty"
        T, P, stop = [[] for _ in prompts], [[] for _ in prompts], {s[0] for s in self.stop}
        for i, t, lp, _ in self._run(prompts, bs, max_new):
            if t not in stop: T[i].append(t); P[i].append(float(lp[t]))
        return [dict(answer=self.tok.decode(t, skip_special_tokens=True).strip(), conf=math.exp(sum(p) / len(p)) if p else 0.0) for t, p in zip(T, P)]

    def yesno(self, prompts, bs=16):
        mx, out = self.mx, [None] * len(prompts)
        first = lambda ws: sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in ws})
        Y, N = mx.array(first(["Yes", "yes"])), mx.array(first(["No", "no"]))
        for i, _, lp, _ in self._run(prompts, bs, 1):
            if out[i] is None: out[i] = float(mx.sigmoid((mx.logsumexp(lp[Y]) - mx.logsumexp(lp[N])).astype(mx.float32)))
        return out

    def sample(self, prompts, bs=16, k=exp6.K, temp=exp6.TEMP, max_new=24, seed=0):
        """Each prompt is processed once, and its k samples continue from that shared state."""
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.models.cache import make_prompt_cache
        mx, stop, out = self.mx, {s[0] for s in self.stop}, []; mx.random.seed(seed); draw = (lambda lp: mx.random.categorical(lp / temp)) if temp else None
        for p in prompts:
            ids = self.tok.encode(p, add_special_tokens=False); c = make_prompt_cache(self.model); self.model(mx.array(ids[:-1])[None], cache=c); mx.eval([x.state for x in c])
            g = BatchGenerator(self.model, max_tokens=max_new, stop_tokens=self.stop, sampler=draw, completion_batch_size=k); T = {}
            try:
                for u in g.insert([ids[-1:]] * k, caches=[copy.deepcopy(c) for _ in range(k)], all_tokens=[ids[:-1]] * k): T[u] = []
                while r := g.next_generated():
                    for x in r: x.token in stop or T[x.uid].append(x.token)
            finally: g.close()
            out.append([self.tok.decode(t, skip_special_tokens=True).strip() for t in T.values()])
        return out

def sample(lm, prompts, bs=16, k=exp6.K, temp=exp6.TEMP):
    """k sampled answers per prompt. Uses every GPU that holds a copy of the model."""
    if hasattr(lm, "sample"): return lm.sample(prompts, bs, k, temp)
    if not lm.replicas: return exp6.sample(lm, prompts, max(1, bs // 4), k, temp)
    torch, out, order = lm.torch, [None] * len(prompts), sorted(range(len(prompts)), key=lambda i: -len(prompts[i])); models = (lm.model, *lm.replicas)
    def work(m, mine):                                 # a fixed share and a fixed seed per GPU, so a repeated run draws the same samples
        dev, tok, b = next(m.parameters()).device, copy.deepcopy(lm.tok), max(1, bs // 4)
        if dev.type == "cuda":
            with torch.cuda.device(dev): torch.cuda.manual_seed(0)
        with torch.no_grad():
            for i in range(0, len(mine), b):
                idx = mine[i:i + b]; x = tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(dev)
                g = m.generate(**x, max_new_tokens=24, do_sample=True, temperature=temp, top_p=1.0, top_k=0, repetition_penalty=1.0, num_return_sequences=k, pad_token_id=tok.pad_token_id)[:, x["input_ids"].shape[1]:]
                t = [s.strip() for s in tok.batch_decode(g, skip_special_tokens=True)]
                for r, j in enumerate(idx): out[j] = t[r * k:(r + 1) * k]
    with ThreadPoolExecutor(len(models)) as pool:
        for f in [pool.submit(work, m, order[j::len(models)]) for j, m in enumerate(models)]: f.result()
    return out

def load(backend="auto"):
    """auto: a CUDA GPU if there is one, then Apple Silicon, then a CPU (slow)."""
    if backend == "auto":
        import torch
        if torch.cuda.is_available(): backend = "torch"
        else:
            try: import mlx_lm; backend = "mlx"                              # noqa: F401
            except ImportError: backend = "torch"
    if backend == "mlx": return MLXLM()
    import torch
    return exp.LM(exp.MODELS["3B"], "float16" if torch.cuda.is_available() else "float32")
