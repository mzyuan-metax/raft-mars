#!/usr/bin/env python
"""hcsparseSpMM 能力边界探测（经 cupy-mars 稀疏乘路径）"""
import numpy as np, cupy as cp
from cupyx.scipy import sparse

def probe(desc, dt, trans_a, m, n, k):
    try:
        rng = np.random.default_rng(3)
        Ad = (rng.random((m, n)) * (rng.random((m, n)) < 0.1)).astype(dt)
        x = rng.random((n, k)).astype(dt)
        A = sparse.csr_matrix(cp.asarray(Ad))
        if trans_a:
            y = A.T @ cp.asarray(x)
        else:
            y = A @ cp.asarray(x)
        cp.cuda.Stream.null.synchronize()
        ref = (Ad.T if trans_a else Ad) @ x
        err = float(cp.abs(y - cp.asarray(ref)).max() / max(float(cp.abs(cp.asarray(ref)).max()), 1e-9))
        return f"OK relerr={err:.2e} shape={y.shape}"
    except Exception as e:
        return f"FAIL {type(e).__name__}: {str(e)[:90]}"

for dt in (np.float32, np.float64):
    print(f"SpMM N,N {dt.__name__}: {probe('NN', dt, False, 100, 50, 4)}")
    print(f"SpMM T,N {dt.__name__}: {probe('TN', dt, True, 100, 50, 4)}")
