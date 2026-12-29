"""Makes the v2 modules importable, so v3 builds on them instead of copying them."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
V2 = os.environ.get("SMART_RAG_V2", os.path.join(ROOT, "improved_v2"))
for p in (V2, HERE):
    if os.path.isdir(p) and p not in sys.path: sys.path.insert(0, p)
import exp, exp3, exp6                                                       # noqa: E402,F401
RESULTS = os.path.join(HERE, "results")

def reranker():
    """v2's cross-encoder, unchanged on CUDA. On a Mac it uses the Apple GPU in small batches: v2's batch of 256 fills the memory of a laptop."""
    import torch
    ce = exp3.Reranker()
    if ce.dev == "cuda": return ce
    if torch.backends.mps.is_available(): ce.dev = "mps"; ce.m = ce.m.to("mps")
    return lambda pairs: ce(pairs, 32)

import socket
if not hasattr(socket, "_ipv4_first"):          # on a network with broken IPv6, Python waits minutes per address before trying IPv4
    socket._ipv4_first = socket.getaddrinfo
    socket.getaddrinfo = lambda *a, **k: sorted(socket._ipv4_first(*a, **k), key=lambda x: x[0] != socket.AF_INET)
