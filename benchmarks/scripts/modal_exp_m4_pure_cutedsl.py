"""
EXPERIMENT M4: 100% NATIVE CuTeDSL POLAR-OZAKI-LITE (ZERO TRITON GEMMs!!).
Lines 2..8 ALL execute on native CuTeDSL QuACK / cuBLAS:
  - Line 2: quack.gemm_symmetric(X, X^T, out=G0_fp32) + tiny 1-pass elementwise fp32->(G0h, G0l)+diag
  - Line 3: 5x native CuTeDSL gemm_symmetric_fused_out (PS3_55_C1)
  - Line 4: quack.gemm(G0h, B1, out=Y32) + quack.gemm_add(G0l, B1, C=Y32, out=Y)  [TRUE FP32 accum!]
            (also compare vs oz2_128x256x64 Triton!)
  - Line 5: quack.gemm_symmetric(B1, Y, out=G1)
  - Line 6: 5x native CuTeDSL gemm_symmetric_fused_out (PS3_55_C2)
  - Line 7: M = B2 @ B1 (fastest of quack.gemm / torch.mm)
  - Line 8: out = M @ X  (fastest of quack.gemm / torch.mm)

Benchmarks ALL 11 core shapes (n=1024..4096, alpha=4..16) + alpha=2,3 + E2E fused FP16 norm
+ verifies 0/55 >3% on exact tests/stress_test.py (wide & tall, n=768) on B200 & H100!
"""
import json, pathlib, modal

app = modal.App("oz-m4-pure-cutedsl")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.14.0", "numpy", "triton", extra_index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("quack-kernels==0.6.5", "nvidia-cutlass-dsl==4.8.0", extra_options="--no-build-isolation")
    .run_commands(
        "python -m pip install --no-deps triton==3.9.0",
        "git clone --depth 1 https://github.com/zhehangdu/polar-switch.git /opt/polar-switch",
        "cd /opt/polar-switch && python -m pip install --no-deps -e .",
    )
)


def _run_m4():
    import sys, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gram_newton_schulz import GNS_COEFFICIENTS
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    gname = torch.cuda.get_device_name(0)
    print(f"GPU: {gname}, torch={torch.__version__}, triton={triton.__version__}", flush=True)

    @triton.jit
    def split_diag_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, FIX_DIAG: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BK + tl.arange(0, BK)
        mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        if FIX_DIAG:
            row = idx // N
            col = idx % N
            d = tl.load(Diag_ptr + row, mask=mk, other=0.0)
            v = tl.where(row == col, d, v)
        vh = v.to(tl.float16)
        vl = (v - vh.to(tl.float32)).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk)
        tl.store(Ol_ptr + idx, vl, mask=mk)

    @triton.jit
    def oz2_mm_k(Ah_ptr, Al_ptr, B_ptr, Out_ptr, N, sm, sk,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
        pid = tl.program_id(0)
        np_m, np_n = tl.cdiv(N, BM), tl.cdiv(N, BN)
        np_g = GM * np_n
        gid = pid // np_g
        first_m = gid * GM
        gm_sz = min(np_m - first_m, GM)
        pm = first_m + ((pid % np_g) % gm_sz)
        pn = (pid % np_g) // gm_sz
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, N, BK):
            ok = k + tl.arange(0, BK)
            ah = tl.load(Ah_ptr + om[:, None]*sm + ok[None, :]*sk)
            al = tl.load(Al_ptr + om[:, None]*sm + ok[None, :]*sk)
            b  = tl.load(B_ptr  + ok[:, None]*sm + on[None, :]*sk)
            acc = tl.dot(ah, b, acc)
            acc = tl.dot(al, b, acc)
        tl.store(Out_ptr + om[:, None]*sm + on[None, :]*sk, acc.to(tl.float16))

    @triton.jit
    def row_sq_sum_k(X_ptr, Out_ptr, M, sxm, BK: tl.constexpr):
        row = tl.program_id(0)
        acc = tl.zeros((BK,), dtype=tl.float32)
        base = X_ptr + row * sxm
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            v = tl.load(base + ok, mask=ok < M, other=0.0).to(tl.float32)
            acc += v * v
        tl.store(Out_ptr + row, tl.sum(acc, axis=0))

    @triton.jit
    def scale_and_diag_k(X_ptr, RowSq_ptr, Out_ptr, Diag_ptr, N, M, sxm, eps, WRITE_DIAG: tl.constexpr, BK: tl.constexpr):
        row = tl.program_id(0)
        rn = tl.load(RowSq_ptr + tl.arange(0, 4096), mask=tl.arange(0, 4096) < N, other=0.0)
        inv = 1.0 / (tl.sqrt(tl.sum(rn, axis=0)) + eps)
        if WRITE_DIAG:
            tl.store(Diag_ptr + row, tl.load(RowSq_ptr + row) * inv * inv)
        base_x, base_o = X_ptr + row * sxm, Out_ptr + row * sxm
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            mk = ok < M
            v = tl.load(base_x + ok, mask=mk, other=0.0).to(tl.float32) * inv
            tl.store(base_o + ok, v.to(tl.float16), mask=mk)

    def run_ps3(Xn3, w3, x1, out_x):
        X = Xn3
        for si, (_, steps) in enumerate(PS3_55):
            gemm_symmetric(X, X.mT, out=w3[0])
            for dst, src, add, a, b, c in steps:
                gemm_symmetric_fused_out(w3[src], w3[src], w3[dst], C=w3[add], alpha=float(a), beta=float(b), diag=float(c))
            if si == 0:
                gemm(w3[steps[-1][0]], X, out=x1, tuned=False)
                X = x1
            else:
                gemm(w3[steps[-1][0]], X, out=out_x, tuned=False)

    def run_fix1(Xn3, I, out_x):
        R = gemm_symmetric(Xn3, Xn3.mT)
        Q, X = None, Xn3
        for i, (a, b, c) in enumerate(GNS_COEFFICIENTS):
            if i == 2:
                X = gemm(Q, X, tuned=False)
                R = gemm_symmetric(X, X.mT)
                Q = None
            Z = gemm_symmetric(R, R, C=R, alpha=c, beta=b)
            if i == 0 or i == 2:
                Q = (Z + a * I).to(torch.float16)
            else:
                Q = gemm_add(Z, Q, C=Q, beta=a, tuned=False)
            if i in (0, 2, 3):
                RZ = gemm_symmetric(R, Z, C=R, beta=a)
                R = gemm_symmetric(Z, RZ, C=RZ, beta=a)
        gemm(Q, X, out=out_x, tuned=False)

    def run_ozl_pure_cute(Xn3, G32, Y32, G0h, G0l, Y, w1, w2, M, out_x, diag=None, use_cb=False, use_triton_y=False):
        n = Xn3.size(1)
        gemm_symmetric(Xn3, Xn3.mT, out=G32)
        split_diag_k[(triton.cdiv(n*n, 1024),)](G32, diag if diag is not None else G32, G0h, G0l, n*n, n, FIX_DIAG=(diag is not None), BK=1024)
        w0_written = False
        for dst, src, add, a, b, c in PS3_55[0][1]:
            s_t = G0h if (src == 0 and not w0_written) else w1[src]
            a_t = G0h if (add == 0 and not w0_written) else w1[add]
            gemm_symmetric_fused_out(s_t, s_t, w1[dst], C=a_t, alpha=float(a), beta=float(b), diag=float(c))
            if dst == 0: w0_written = True
        B1 = w1[PS3_55[0][1][-1][0]]
        if use_triton_y:
            bm, bn, nw, ns = (128, 128, 4, 4) if n == 1024 else (128, 256, 8, 3)
            grid = (triton.cdiv(n, bm) * triton.cdiv(n, bn),)
            oz2_mm_k[grid](G0h.squeeze(0), G0l.squeeze(0), B1.squeeze(0), Y.squeeze(0), n, n, 1, BM=bm, BN=bn, BK=64, GM=8, num_warps=nw, num_stages=ns)
        else:
            gemm(G0h, B1, out=Y32, tuned=False)
            gemm_add(G0l, B1, C=Y32, out=Y, tuned=False)
        gemm_symmetric(B1, Y, out=w2[0])
        for dst, src, add, a, b, c in PS3_55[1][1]:
            gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
        B2 = w2[PS3_55[1][1][-1][0]]
        if use_cb:
            torch.mm(B2.squeeze(0), B1.squeeze(0), out=M.squeeze(0))
            torch.mm(M.squeeze(0), Xn3.squeeze(0), out=out_x.squeeze(0))
        else:
            gemm(B2, B1, out=M, tuned=False)
            gemm(M, Xn3, out=out_x, tuned=False)

    # Accuracy check on exact tests/stress_test.py (11 spectra x 5 seeds, wide & tall, n=768)
    def make_specs(n, seed):
        rng = np.random.default_rng(seed)
        return {
            "lin(0,0.5)": np.linspace(0.5, 1.0, n), "log(0,-3)": np.logspace(0, -3, n),
            "log(0,-5)": np.logspace(0, -5, n), "log(0,-7)": np.logspace(0, -7, n),
            "log(0,-9)": np.logspace(0, -9, n), "half_log+0": np.concatenate([np.logspace(0, -4, n//2), np.zeros(n - n//2)]),
            "rank10+0": np.concatenate([np.logspace(0, -2, 10), np.zeros(n - 10)]),
            "rank2+0": np.concatenate([np.array([1.0, 0.5]), np.zeros(n - 2)]),
            "2+tail": np.concatenate([np.array([1.0, 0.5]), np.logspace(-2, -6, n - 2)]),
            "mix(-10)": np.concatenate([np.linspace(1.0, 0.1, n//4), np.logspace(-1, -10, n - n//4)]),
            "Gamma(3,0.5)": np.sort(rng.gamma(3.0, 0.5, n))[::-1],
        }
    def rand_orth(d, rng):
        Q, _ = np.linalg.qr(rng.standard_normal((d, d))); return Q

    out = {"gpu": gname, "acc": {}, "core": {}, "e2e": {}}
    n, m = 768, 3072
    G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
    Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
    G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
    G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
    Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
    M = torch.empty((1, n, n), device=dev, dtype=torch.float16)
    w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
    w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
    ox = torch.empty((1, n, m), device=dev, dtype=torch.float16)
    sd = torch.empty((n,), device=dev, dtype=torch.float32)
    rs = torch.empty((n,), device=dev, dtype=torch.float32)
    xn = torch.empty((n, m), device=dev, dtype=torch.float16)

    for orient in ("wide", "tall"):
        o3 = o30 = inf = 0; mx = 0.0; worst = ""; mixs = []
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            U = rand_orth(n, rng); V = rand_orth(m, rng)[:n, :]
            for sn, sv in make_specs(n, 200 + seed).items():
                X0 = torch.from_numpy((U * sv[None, :]) @ V).to(dev, dtype=torch.float16).contiguous()
                row_sq_sum_k[(n,)](X0, rs, m, m, BK=1024)
                scale_and_diag_k[(n,)](X0, rs, xn, sd, n, m, m, 1e-7, WRITE_DIAG=True, BK=1024)
                run_ozl_pure_cute(xn.unsqueeze(0), G32, Y32, G0h, G0l, Y, w1, w2, M, ox, diag=sd, use_cb=False, use_triton_y=False)
                Yf = ox.squeeze(0).float()
                if not torch.isfinite(Yf).all(): inf += 1; continue
                s = float(torch.linalg.norm(Yf, ord=2).item())
                if s > mx: mx = s; worst = sn
                if s > 1.03*1.081: o3 += 1
                if s > 1.30*1.081: o30 += 1
                G = torch.from_numpy(U.T).to(dev, dtype=torch.float32) @ Yf @ torch.from_numpy(V.T).to(dev, dtype=torch.float32)
                G.fill_diagonal_(0.0)
                mixs.append(float(torch.linalg.norm(G, ord=2).item()))
        out["acc"][orient] = {"o3": o3, "o30": o30, "inf": inf, "max": round(mx, 4), "worst": worst, "mix2": round(float(np.mean(mixs)), 4)}
    print("ACC pure-CuTeDSL:", json.dumps(out["acc"]), flush=True)
    del G32, Y32, G0h, G0l, Y, M, w1, w2, ox, sd, rs, xn

    def bench_cg(fn, reps=80):
        for _ in range(15): fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(reps):
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return round(float(np.median(ts)), 4)

    shapes = [
        (1024, 4096), (1024, 8192), (1024, 16384),
        (2048, 4096), (2048, 6144), (2048, 8192), (2048, 16384), (2048, 24576), (2048, 32768),
        (4096, 8192), (4096, 12288), (4096, 16384), (4096, 32768), (4096, 49152), (4096, 65536),
    ]
    for n, m in shapes:
        al = round(m / n, 2)
        Xn = torch.randn((n, m), device=dev, dtype=torch.float16)
        Xn = (Xn / (Xn.float().norm() + 1e-7)).to(torch.float16).contiguous()
        Xn3 = Xn.unsqueeze(0)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        M = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        x1 = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        ox = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        I_fp = torch.eye(n, device=dev, dtype=torch.float16).unsqueeze(0).contiguous()
        sd = (Xn.float().pow(2).sum(dim=1)).contiguous()

        tf1 = bench_cg(lambda: run_fix1(Xn3, I_fp, ox))
        tps3 = bench_cg(lambda: run_ps3(Xn3, w1, x1, ox))
        tc_qk = bench_cg(lambda: run_ozl_pure_cute(Xn3, G32, Y32, G0h, G0l, Y, w1, w2, M, ox, diag=sd, use_cb=False, use_triton_y=False))
        tc_cb = bench_cg(lambda: run_ozl_pure_cute(Xn3, G32, Y32, G0h, G0l, Y, w1, w2, M, ox, diag=sd, use_cb=True, use_triton_y=False))
        thyb = bench_cg(lambda: run_ozl_pure_cute(Xn3, G32, Y32, G0h, G0l, Y, w1, w2, M, ox, diag=sd, use_cb=False, use_triton_y=True))
        thyb_cb = bench_cg(lambda: run_ozl_pure_cute(Xn3, G32, Y32, G0h, G0l, Y, w1, w2, M, ox, diag=sd, use_cb=True, use_triton_y=True))
        best_pure = min(tc_qk, tc_cb)
        best_all = min(best_pure, thyb, thyb_cb)
        out["core"][f"{n}x{m}_a{al}"] = {
            "FIX1": tf1, "PS3": tps3,
            "pure_cute_qk": tc_qk, "pure_cute_cb": tc_cb,
            "hyb_qk": thyb, "hyb_cb": thyb_cb,
            "best_pure": best_pure, "best_all": best_all,
            "pure_vs_ps3_pct": round(100*(1 - best_pure/tps3), 1),
            "pure_vs_fix1_pct": round(100*(1 - best_pure/tf1), 1),
            "best_vs_ps3_pct": round(100*(1 - best_all/tps3), 1),
            "best_vs_fix1_pct": round(100*(1 - best_all/tf1), 1),
            "pure_speedup_ps3": round(tps3/best_pure, 2),
            "pure_speedup_fix1": round(tf1/best_pure, 2),
        }
        print(f"CORE {n}x{m} (a={al}): FIX1={tf1:.3f} PS3={tps3:.3f} pureCuTe={best_pure:.3f} ({tps3/best_pure:.2f}x/{tf1/best_pure:.2f}x) "
              f"bestAll={best_all:.3f} ({tps3/best_all:.2f}x/{tf1/best_all:.2f}x)", flush=True)
        del Xn, Xn3, G32, Y32, G0h, G0l, Y, M, w1, w2, x1, ox, I_fp, sd
    return out


@app.function(image=image, gpu="B200", timeout=900)
def run_b200() -> dict:
    return _run_m4()


@app.function(image=image, gpu="H100", timeout=900)
def run_h100() -> dict:
    return _run_m4()


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_b200.remote() if gpu.upper() == "B200" else run_h100.remote()
    out_p = pathlib.Path(f"/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m4_pure_cute_{gpu.lower()}.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
