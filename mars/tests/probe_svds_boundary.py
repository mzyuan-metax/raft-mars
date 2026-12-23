#!/usr/bin/env python
"""svds/eigsh dtype × solver 边界探测（hcsparseSpMM float 缺口定界）"""
import numpy as np, cupy as cp
from cupyx.scipy import sparse
from pylibraft.sparse.linalg import eigsh, svds

def probe_svds(dt, solver):
    m, n, k = 400, 200, 4
    rng = np.random.default_rng(11)
    B = (rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.1)).astype(dt)
    s_ref = np.linalg.svd(B.astype(np.float64), compute_uv=False)[:k]
    try:
        res = svds(sparse.csr_matrix(cp.asarray(B)), k=k, seed=42, solver=solver)
        u, s, vt = res
        s = s.get() if hasattr(s, "get") else np.asarray(s)
        s = np.sort(np.abs(s))[::-1]
        rel = np.abs(s - s_ref) / np.maximum(np.abs(s_ref), 1e-8)
        return f"OK maxrel={rel.max():.2e}"
    except Exception as e:
        msg = str(e).replace("\n", " ")[:110]
        return f"FAIL {type(e).__name__}: {msg}"

def probe_eigsh(dt):
    n, k = 800, 5
    rng = np.random.default_rng(7)
    D = (rng.standard_normal((n, n))).astype(dt)
    D = (D + D.T) / 2
    mask = rng.random((n, n)) < 0.03
    mask = np.triu(mask, 1); mask = mask | mask.T
    D = D * mask
    w_ref = np.linalg.eigvalsh(D.astype(np.float64))
    idx = np.argsort(-np.abs(w_ref))[:k]
    ref = w_ref[idx]
    try:
        w, v = eigsh(sparse.csr_matrix(cp.asarray(D)), k=k, which="LM")
        w = w.get() if hasattr(w, "get") else np.asarray(w)
        w = np.asarray(w).ravel()
        got = np.sort(np.abs(w))[::-1]
        rel = np.abs(got - np.abs(ref)) / np.maximum(np.abs(ref), 1e-8)
        return f"OK maxrel={rel.max():.2e}"
    except Exception as e:
        return f"FAIL {type(e).__name__}: {str(e)[:100]}"

for dt in (np.float32, np.float64):
    for solver in ("randomized", "lanczos"):
        print(f"svds {dt.__name__}/{solver}: {probe_svds(dt, solver)}")
for dt in (np.float32, np.float64):
    print(f"eigsh {dt.__name__}: {probe_eigsh(dt)}")
