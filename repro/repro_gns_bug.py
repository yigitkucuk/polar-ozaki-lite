#!/usr/bin/env python3
"""
Zero-dependency reproducer for the triple non-commutativity / symmetry-mirroring
bug in Dao-AILab/gram-newton-schulz (commit e45d0aca, v0.1.6), also copied in
zhehangdu/polar-switch and invoked by microsoft/dion (use_gram_newton_schulz=True).

Uses only Python standard library (struct.pack('e', ...) for exact IEEE-754 FP16
and exact bit-level round-to-nearest-even for BF16). Runs in ~1-2 seconds.
"""
import math
import random
import struct

RAW_PE = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]
SF = 1.05
CENTER = 1.0795859163621828  # Polar Switch Table 4 centering for GNS (bound U = 1.212979)
GNS_COEFFS = [
    (a / SF * (CENTER if i == 4 else 1.0),
     b / SF**3 * (CENTER if i == 4 else 1.0),
     c / SF**5 * (CENTER if i == 4 else 1.0))
    for i, (a, b, c) in enumerate(RAW_PE)
]

def f16(x: float) -> float:
    return struct.unpack('<e', struct.pack('<e', max(-65504.0, min(65504.0, x))))[0]

def bf16(x: float) -> float:
    u = struct.unpack('<I', struct.pack('<f', x))[0]
    if (u & 0x7F800000) == 0x7F800000:
        return x
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack('<f', struct.pack('<I', u))[0]

def mm(A, B, C=None, alpha=1.0, beta=0.0, sym_lower=False, rnd=f16):
    m, k = len(A), len(A[0])
    n = len(B[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        j_end = (i + 1) if sym_lower else n
        Ai = A[i]
        for j in range(j_end):
            acc = 0.0
            for p in range(k):
                acc += Ai[p] * B[p][j]
            val = alpha * acc + (beta * C[i][j] if (C is not None and beta != 0.0) else 0.0)
            rv = rnd(val)
            out[i][j] = rv
            if sym_lower and i != j:
                out[j][i] = rv
    return out

def tr(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def eye(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

def gns(X0, q_left_z, q_sym, r_sym, rnd=f16, resets=(2,)):
    tall = len(X0) > len(X0[0])
    X = [[rnd(v) for v in row] for row in X0]
    n = len(X[0]) if tall else len(X)
    R = mm(tr(X), X, sym_lower=True, rnd=rnd) if tall else mm(X, tr(X), sym_lower=True, rnd=rnd)
    I = eye(n)
    Q = None
    for i, (a, b, c) in enumerate(GNS_COEFFS):
        if i in resets and i != 0:
            X = mm(X, Q, rnd=rnd) if tall else mm(Q, X, rnd=rnd)
            R = mm(tr(X), X, sym_lower=True, rnd=rnd) if tall else mm(X, tr(X), sym_lower=True, rnd=rnd)
            Q = None
        Z = mm(R, R, C=R, alpha=c, beta=b, sym_lower=True, rnd=rnd)
        if i == 0 or i in resets:
            Q = [[rnd(Z[r][col] + (a if r == col else 0.0)) for col in range(n)] for r in range(n)]
        else:
            Q = mm(Q, Z, C=Q, beta=a, sym_lower=q_sym, rnd=rnd) if q_left_z else mm(Z, Q, C=Q, beta=a, sym_lower=q_sym, rnd=rnd)
        if i < len(GNS_COEFFS) - 1 and (i + 1) not in resets:
            RZ = mm(R, Z, C=R, beta=a, sym_lower=r_sym, rnd=rnd)
            R = mm(Z, RZ, C=RZ, beta=a, sym_lower=r_sym, rnd=rnd)
    return mm(X, Q, rnd=rnd) if tall else mm(Q, X, rnd=rnd)

def rand_orth(rng, rows, cols):
    M = [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]
    for j in range(cols):
        for _ in range(2):
            for k in range(j):
                dot = sum(M[i][k] * M[i][j] for i in range(rows))
                for i in range(rows):
                    M[i][j] -= dot * M[i][k]
        nrm = math.sqrt(sum(M[i][j]**2 for i in range(rows)))
        for i in range(rows):
            M[i][j] /= nrm
    return M

def spec_norm(A):
    m, n = len(A), len(A[0])
    v = [1.0 / math.sqrt(n)] * n
    s = 0.0
    for _ in range(25):
        u = [sum(A[i][j] * v[j] for j in range(n)) for i in range(m)]
        s = math.sqrt(sum(x * x for x in u))
        if s == 0.0:
            return 0.0
        u = [x / s for x in u]
        v = [sum(A[i][j] * u[i] for i in range(m)) for j in range(n)]
        vn = math.sqrt(sum(x * x for x in v))
        v = [x / vn for x in v]
    return s

def main():
    n, m = 32, 128
    spec = [10.0 ** (-3.0 * i / (n - 1)) for i in range(n)]
    fn = math.sqrt(sum(s * s for s in spec)) + 1e-7
    spec = [s / fn for s in spec]

    for dtype_name, rnd in [("FP16", f16), ("BF16", bf16)]:
        print(f"\n=== {dtype_name} | WIDE {n}x{m} vs TALL {m}x{n} | logspace(0,-3) | 5 trials | U=1.2130 ===")
        for tall in (False, True):
            label = f"TALL {m}x{n}" if tall else f"WIDE {n}x{m}"
            variants = [
                ("OFF_QuACK symL(Q@Z)", True,  True,  True),
                ("OFF_Torch full(Q@Z)", True,  False, False),
                ("FIX1      full(Z@Q)" if not tall else "FIX1      full(Q@Z)", tall, False, True),
                ("FIX2      full(all)", tall,  False, False),
            ]
            totals = {v[0]: [0.0, 0.0] for v in variants}
            for t in range(5):
                rng = random.Random(100 + t)
                U = rand_orth(rng, n, n)
                V = rand_orth(rng, m, n)
                if not tall:
                    X0 = [[sum(U[i][k] * spec[k] * V[j][k] for k in range(n)) for j in range(m)] for i in range(n)]
                else:
                    X0 = [[sum(V[i][k] * spec[k] * U[j][k] for k in range(n)) for j in range(n)] for i in range(m)]
                for name, qlz, qs, rs in variants:
                    Xo = gns(X0, qlz, qs, rs, rnd=rnd)
                    sp = spec_norm(Xo)
                    if not tall:
                        Y = mm(tr(U), mm(Xo, V, rnd=float), rnd=float)
                    else:
                        Y = mm(tr(U), tr(mm(tr(V), Xo, rnd=float)), rnd=float)
                    off = math.sqrt(sum(Y[i][j]**2 for i in range(n) for j in range(n) if i != j) / n)
                    totals[name][0] += sp / 5.0
                    totals[name][1] += off / 5.0
            print(f"  [{label}]")
            for name, *_ in variants:
                print(f"    {name:22s}: mean_spec={totals[name][0]:.4f}  mean_mixF={totals[name][1]:.5f}")

if __name__ == "__main__":
    main()
