#!/usr/bin/env python
"""verify_raft.py — raft-mars 双轨验证（真卡）：
轨 1（上游语义参考）：pylibraft 功能面——rmat/device_ndarray/Handle/Stream/
  eigsh/svds 行为契约（与上游 test_random.py/test_sparse.py 同构）。
轨 2（数值正确性）：eigsh/svds vs numpy CPU 参考（随机矩阵族）；
  rmat 边界/确定性/度分布统计。
stderr 零 HCR 由运行器外层检查。
"""
import sys
import numpy as np

PASS = 0
FAIL = 0

def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name} {detail}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")

def main():
    print("=== raft-mars verify (Mars GPU) ===")
    from pylibraft.common import DeviceResources, device_ndarray, Handle
    from pylibraft.common.cuda import Stream
    from pylibraft.random import rmat

    # ---- 1. rmat: bounds + determinism (upstream test_random.py pattern) ----
    print("[1] rmat")
    rs, cs = 16, 18
    max_scale = max(rs, cs)
    rng = np.random.default_rng(42)
    theta = rng.random(max_scale * 4)
    for i in range(max_scale):
        a, b, c, d = theta[4*i], theta[4*i+1], theta[4*i+2], theta[4*i+3]
        t = a + b + c + d
        theta[4*i], theta[4*i+1], theta[4*i+2], theta[4*i+3] = a/t, b/t, c/t, d/t
    theta_dev = device_ndarray(theta.astype(np.float32))
    n_edges = 20000
    out_buff = np.empty((n_edges, 2), dtype=np.int32)
    out_dev = device_ndarray(out_buff)
    handle = DeviceResources()
    rmat(out_dev, theta_dev, rs, cs, 12345, handle=handle)
    handle.sync_stream() if hasattr(handle, "sync_stream") else None
    try:
        handle.sync()
    except Exception:
        pass
    out = out_dev.copy_to_host()
    check("rmat col0 range", bool(np.all(out[:, 0] >= 0) and np.all(out[:, 0] < 2**rs)))
    check("rmat col1 range", bool(np.all(out[:, 1] >= 0) and np.all(out[:, 1] < 2**cs)))
    rmat(out_dev, theta_dev, rs, cs, 12345, handle=handle)
    out2 = out_dev.copy_to_host()
    check("rmat determinism (same seed)", bool(np.array_equal(out, out2)))
    rmat(out_dev, theta_dev, rs, cs, 54321, handle=handle)
    out3 = out_dev.copy_to_host()
    check("rmat seed sensitivity", not bool(np.array_equal(out, out3)))
    # degree distribution sanity: row indices roughly geometric-ish (rmat property)
    rows = out[:, 0]
    check("rmat nonzero coverage", len(np.unique(rows)) > 100,
          f"(unique rows={len(np.unique(rows))})")

    # ---- 2. device_ndarray / Handle / Stream smoke ----
    print("[2] device_ndarray/Handle/Stream")
    arr = np.arange(1000, dtype=np.float32).reshape(10, 100)
    darr = device_ndarray(arr)
    back = darr.copy_to_host()
    check("device_ndarray roundtrip", bool(np.array_equal(arr, back)))
    h = Handle()
    check("Handle construct", h is not None)
    s = Stream()
    s.sync()
    check("Stream create+sync", True)
    del s

    # ---- 3. eigsh vs numpy (random symmetric sparse, top-k) ----
    print("[3] lanczos eigsh vs numpy eigh")
    import cupy as cp
    from cupyx.scipy import sparse as cs_mod
    from pylibraft.sparse.linalg import eigsh, svds
    n, k = 1500, 6
    rng2 = np.random.default_rng(7)
    dense = rng2.standard_normal((n, n)).astype(np.float32)
    dense = (dense + dense.T) / 2
    # sparsify: keep top-magnitude entries per row to ~1% density
    mask = rng2.random((n, n)) < 0.02
    mask = np.triu(mask, 1)
    mask = mask | mask.T
    dense_sparse = dense * mask
    # ensure diagonal nonzero-ish structure stays symmetric
    w_ref, v_ref = np.linalg.eigh(dense_sparse.astype(np.float64))
    top_vals_ref = w_ref[-k:][::-1]
    A = cp.asarray(dense_sparse)
    Aspm = cs_mod.csr_matrix(A)
    w_got, v_got = eigsh(Aspm, k=k, which="LM")
    w_got = np.asarray(cp.asnumpy(w_got) if hasattr(w_got, "tocsr") else w_got)
    w_got = np.asarray(w_got).ravel()
    # sort descending
    order = np.argsort(-np.abs(w_got))
    w_got = w_got[order]
    rel = np.abs(w_got - top_vals_ref) / np.maximum(np.abs(top_vals_ref), 1e-8)
    check("eigsh top-k eigenvalues (rel<1e-3)", bool(np.all(rel < 1e-3)),
          f"(max rel={rel.max():.2e})")
    # residual check: ||A v - w v|| for first eigenvector
    v0 = cp.asarray(v_got[:, 0] if v_got.ndim > 1 else v_got)
    Av = Aspm @ v0
    resid = cp.linalg.norm(Av - w_got[0] * v0) / cp.linalg.norm(Av)
    check("eigsh residual (rel<1e-3)", float(resid) < 1e-3, f"(resid={float(resid):.2e})")

    # ---- 4. svds vs numpy (random sparse, top-k singular values) ----
    print("[4] svds vs numpy svd")
    m, nn, kk = 800, 400, 6
    rng3 = np.random.default_rng(11)
    B = rng3.standard_normal((m, nn)).astype(np.float32)
    maskB = rng3.random((m, nn)) < 0.05
    B = B * maskB
    s_ref = np.linalg.svd(B.astype(np.float64), compute_uv=False)[:kk]
    Bg = cs_mod.csr_matrix(cp.asarray(B))
    try:
        res = svds(Bg, k=kk, seed=42)
        # res may be (u, s, vt) or s depending on return_singular_vectors
        if isinstance(res, tuple):
            u, s_got, vt = res
            s_got = np.asarray(cp.asnumpy(s_got) if hasattr(s_got, "shape") and hasattr(s_got, "dtype") else s_got).ravel()
        else:
            s_got = np.asarray(res).ravel()
        s_got = np.sort(np.abs(s_got))[::-1]
        rel_s = np.abs(s_got - s_ref) / np.maximum(np.abs(s_ref), 1e-8)
        check("svds top-k singular values (rel<5e-2)", bool(np.all(rel_s < 5e-2)),
              f"(max rel={rel_s.max():.2e})")
    except Exception as e:
        check("svds randomized", False, f"({type(e).__name__}: {e})")

    print(f"=== SUMMARY: {PASS} PASS / {FAIL} FAIL ===")
    return 1 if FAIL else 0

if __name__ == "__main__":
    sys.exit(main())