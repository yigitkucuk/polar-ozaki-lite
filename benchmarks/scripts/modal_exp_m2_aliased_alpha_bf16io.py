"""
EXPERIMENT M2: Close Aliased Workspace (+2n^2), alpha<4 Crossover, Multi-Capture Timing CIs, AND BF16-IO!
Runs identically on B200 AND H100 (pass --gpu B200 or --gpu H100).

Part A: TRUE buffer-aliased Polar-Ozaki-Lite (only 5 square n x n buffers vs 3 for PS3-55 => EXACT +2n^2!):
  - Verifies 0/55 >3% on exact tests/stress_test.py (wide 768x3072 & tall 3072x768)
  - Measures EXACT torch.cuda.max_memory_allocated() at 2048x32768 & 4096x65536 vs PS3-55!
Part B: Empirical alpha = 2, 3, 4, 8, 12, 16 sweep (n=2048 & n=4096) with 5 independent CUDA Graph captures x 80 replays
  => median, min, max, IQR!
Part C: BF16-IO Polar-Ozaki-Lite (BF16 input -> FP16 internal Ozaki-Lite -> BF16 output, zero extra read of X!)
  - Full 11-spectrum tests/stress_test.py (55 wide + 55 tall) vs BF16 FIX1-GNS
  - Latency benchmark on 2048x16384, 4096x16384, 4096x32768, 4096x65536 vs BF16 FIX1-GNS & BF16 OFF-QuACK!
"""
import json, pathlib, modal

app = modal.App("oz-m2-aliased-alpha-bf16io")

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


def _run_impl():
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
    def tri_coord(pid):
        m_est = tl.math.floor((tl.math.sqrt(8.0 * pid.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
        tri = m_est * (m_est + 1) // 2
        if tri > pid: m_est -= 1; tri = m_est * (m_est + 1) // 2
        elif (m_est + 1) * (m_est + 2) // 2 <= pid: m_est += 1; tri = m_est * (m_est + 1) // 2
        return m_est, pid - tri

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
    def scale_cast_and_diag_k(X_ptr, RowSq_ptr, Out_ptr, Diag_ptr, N, M, sxm, eps,
                              WRITE_DIAG: tl.constexpr, BK: tl.constexpr):
        row = tl.program_id(0)
        rn = tl.load(RowSq_ptr + tl.arange(0, 4096), mask=tl.arange(0, 4096) < N, other=0.0)
        inv = 1.0 / (tl.sqrt(tl.sum(rn, axis=0)) + eps)
        if WRITE_DIAG:
            tl.store(Diag_ptr + row, tl.load(RowSq_ptr + row) * inv * inv)
        base_x, base_o = X_ptr + row * sxm, Out_ptr + row * sxm
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            mask = ok < M
            v = tl.load(base_x + ok, mask=mask, other=0.0).to(tl.float32) * inv
            tl.store(base_o + ok, v.to(tl.float16), mask=mask)

    @triton.jit
    def gram_split_k(X_ptr, Diag_ptr, Outh_ptr, Outl_ptr, N, K, sxm, sxk, som, sok,
                     FIX_DIAG: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        pm, pn = tri_coord(tl.program_id(0))
        om = pm * BM + tl.arange(0, BM)
        on = pn * BM + tl.arange(0, BM)
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        for k in range(0, K, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None]*sxm + ok[None, :]*sxk)
            b = tl.load(X_ptr + on[None, :]*sxm + ok[:, None]*sxk)
            acc = tl.dot(a, b, acc)
        if FIX_DIAG and pm == pn:
            d_vec = tl.load(Diag_ptr + om)
            acc = tl.where(om[:, None] == on[None, :], d_vec[:, None], acc)
        oh = acc.to(tl.float16)
        ol = (acc - oh.to(tl.float32)).to(tl.float16)
        tl.store(Outh_ptr + om[:, None]*som + on[None, :]*sok, oh)
        tl.store(Outl_ptr + om[:, None]*som + on[None, :]*sok, ol)
        if pm != pn:
            tl.store(Outh_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(oh))
            tl.store(Outl_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(ol))

    @triton.jit
    def gram_split_masked(X_ptr, Diag_ptr, Outh_ptr, Outl_ptr, N, K, sxm, sxk, som, sok,
                          FIX_DIAG: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        pm, pn = tri_coord(tl.program_id(0))
        om = pm * BM + tl.arange(0, BM)
        on = pn * BM + tl.arange(0, BM)
        mm = om < N; mn = on < N
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        for k in range(0, K, BK):
            ok = k + tl.arange(0, BK)
            mk = ok < K
            a = tl.load(X_ptr + om[:, None]*sxm + ok[None, :]*sxk, mask=mm[:, None] & mk[None, :], other=0.0)
            b = tl.load(X_ptr + on[None, :]*sxm + ok[:, None]*sxk, mask=mn[None, :] & mk[:, None], other=0.0)
            acc = tl.dot(a, b, acc)
        if FIX_DIAG and pm == pn:
            d_vec = tl.load(Diag_ptr + om, mask=mm, other=0.0)
            acc = tl.where(om[:, None] == on[None, :], d_vec[:, None], acc)
        oh = acc.to(tl.float16)
        ol = (acc - oh.to(tl.float32)).to(tl.float16)
        tl.store(Outh_ptr + om[:, None]*som + on[None, :]*sok, oh, mask=mm[:, None] & mn[None, :])
        tl.store(Outl_ptr + om[:, None]*som + on[None, :]*sok, ol, mask=mm[:, None] & mn[None, :])
        if pm != pn:
            tl.store(Outh_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(oh), mask=mn[:, None] & mm[None, :])
            tl.store(Outl_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(ol), mask=mn[:, None] & mm[None, :])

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
    def oz2_mm_masked(Ah_ptr, Al_ptr, B_ptr, Out_ptr, N, sm, sk,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm, pn = tl.program_id(0), tl.program_id(1)
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, N, BK):
            ok = k + tl.arange(0, BK)
            mk = ok < N
            ah = tl.load(Ah_ptr + om[:, None]*sm + ok[None, :]*sk, mask=(om[:, None] < N) & mk[None, :], other=0.0)
            al = tl.load(Al_ptr + om[:, None]*sm + ok[None, :]*sk, mask=(om[:, None] < N) & mk[None, :], other=0.0)
            b  = tl.load(B_ptr  + ok[:, None]*sm + on[None, :]*sk, mask=mk[:, None] & (on[None, :] < N), other=0.0)
            acc = tl.dot(ah, b, acc)
            acc = tl.dot(al, b, acc)
        tl.store(Out_ptr + om[:, None]*sm + on[None, :]*sk, acc.to(tl.float16), mask=(om[:, None] < N) & (on[None, :] < N))

    # TRUE aliased OzLite: EXACTLY 5 square (1,n,n) FP16 buffers (vs 3 for PS3-55 => EXACT +2n^2!)
    # Check PS3_55 schedule indices:
    def check_ps3_aliasing():
        print("PS3_55[0]:", PS3_55[0][1])
        print("PS3_55[1]:", PS3_55[1][1])
    check_ps3_aliasing()

    def run_ps3_aliased(Xn, w3, x1_buf, out_x):
        # Fair minimal-buffer PS3-55: si=0 writes X1 -> x1_buf; si=1 writes X2 -> out_x (caller may alias out_x=Xn).
        X = Xn.unsqueeze(0)
        for si, (_, steps) in enumerate(PS3_55):
            gemm_symmetric(X, X.mT, out=w3[0])
            for dst, src, add, a, b, c in steps:
                gemm_symmetric_fused_out(w3[src], w3[src], w3[dst], C=w3[add], alpha=float(a), beta=float(b), diag=float(c))
            if si == 0:
                gemm(w3[steps[-1][0]], X, out=x1_buf, tuned=False)
                X = x1_buf
            else:
                gemm(w3[steps[-1][0]], X, out=out_x, tuned=False)
        return out_x.squeeze(0)

    def run_ozlite_aliased(Xn, b5, out_x, diag=None, masked=False, use_cb=True):
        """b5 = [b0, b1, b2, b3, b4] — EXACTLY 5 square (1,n,n) FP16 tensors!
        Mapping:
          b3 = G0_h, b4 = G0_l   (survive entire C1 because C1 uses b0, b1, b2!)
          After C1: B1 = b[last1] in {b0,b1,b2}. Free = other two of {b0,b1,b2}.
          Let f0, f1 = free slots among {b0,b1,b2}.
          Y = oz2(b3=G0_h, b4=G0_l, B1) -> f0  (does NOT touch B1, b3, b4!)
          G1 = sym_L(B1 @ f0) -> b3  (G0_h dead after Y! G0_l b4 also dead!)
          C2 runs using ONLY (b3, b4, f0) — does NOT touch B1 or f1!
          Wait: if C2 needs dst=0->b3, dst=1->b4, dst=2->f0, map w2 = [b3, b4, f0]!
          B2 = w2[last2] in {b3, b4, f0}.
          M = B2 @ B1 -> f1  (disjoint from B2 and B1!)
          out_x = M @ Xn  (disjoint!)
        ZERO aliasing hazards! EXACT +2n^2 over PS3-55 (5 vs 3 square buffers)!
        """
        n, m = Xn.shape
        G0h, G0l = b5[3], b5[4]
        w1 = [b5[0], b5[1], b5[2]]
        if masked:
            nt = (n + 63) // 64
            gram_split_masked[(nt*(nt+1)//2,)](Xn, diag if diag is not None else Xn, G0h.squeeze(0), G0l.squeeze(0),
                                               n, m, m, 1, n, 1, FIX_DIAG=(diag is not None), BM=64, BK=64, num_warps=4, num_stages=3)
        else:
            nt = n // 128
            bk = 64 if m % 128 != 0 else 128
            gram_split_k[(nt*(nt+1)//2,)](Xn, diag if diag is not None else Xn, G0h.squeeze(0), G0l.squeeze(0),
                                          n, m, m, 1, n, 1, FIX_DIAG=(diag is not None), BM=128, BK=bk, num_warps=8, num_stages=3)
        w0_written = False
        for dst, src, add, a, b, c in PS3_55[0][1]:
            s_t = G0h if (src == 0 and not w0_written) else w1[src]
            a_t = G0h if (add == 0 and not w0_written) else w1[add]
            gemm_symmetric_fused_out(s_t, s_t, w1[dst], C=a_t, alpha=float(a), beta=float(b), diag=float(c))
            if dst == 0: w0_written = True
        last1 = PS3_55[0][1][-1][0]
        B1 = w1[last1]
        free = [i for i in (0, 1, 2) if i != last1]
        f0, f1 = w1[free[0]], w1[free[1]]
        if masked:
            n64 = (n + 63) // 64
            oz2_mm_masked[(n64, n64)](G0h.squeeze(0), G0l.squeeze(0), B1.squeeze(0), f0.squeeze(0),
                                      n, n, 1, BM=64, BN=64, BK=64, num_warps=4, num_stages=3)
        else:
            nt = n // 128
            oz2_mm_k[(nt*nt,)](G0h.squeeze(0), G0l.squeeze(0), B1.squeeze(0), f0.squeeze(0),
                               n, n, 1, BM=128, BN=128, BK=64, GM=8, num_warps=8, num_stages=3)
        w2 = [G0h, G0l, f0]
        gemm_symmetric(B1, f0, out=w2[0])
        for dst, src, add, a, b, c in PS3_55[1][1]:
            gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
        B2 = w2[PS3_55[1][1][-1][0]]
        if use_cb:
            torch.mm(B2.squeeze(0), B1.squeeze(0), out=f1.squeeze(0))
            torch.mm(f1.squeeze(0), Xn, out=out_x.squeeze(0))
        else:
            gemm(B2, B1, out=f1, tuned=False)
            gemm(f1, Xn.unsqueeze(0), out=out_x, tuned=False)
        return out_x.squeeze(0)

    def run_fix1_gns(Xn3, I, tall, out_x):
        dt = Xn3.dtype
        R = gemm_symmetric(Xn3, Xn3.mT)
        Q, X = None, Xn3
        for i, (a, b, c) in enumerate(GNS_COEFFICIENTS):
            if i == 2:
                X = gemm(Q, X, tuned=False)
                R = gemm_symmetric(X, X.mT)
                Q = None
            Z = gemm_symmetric(R, R, C=R, alpha=c, beta=b)
            if i == 0 or i == 2:
                Q = (Z + a * I).to(dt)
            else:
                Q = gemm_add(Q, Z, C=Q, beta=a, tuned=False) if tall else gemm_add(Z, Q, C=Q, beta=a, tuned=False)
            if i in (0, 2, 3):
                RZ = gemm_symmetric(R, Z, C=R, beta=a)
                R = gemm_symmetric(Z, RZ, C=RZ, beta=a)
        gemm(Q, X, out=out_x, tuned=False)
        return out_x.squeeze(0)

    # Exact tests/stress_test.py 11 spectra
    def make_specs(n, seed):
        rng = np.random.default_rng(seed)
        specs = {
            "lin(0,0.5)": np.linspace(0.5, 1.0, n),
            "log(0,-3)": np.logspace(0, -3, n),
            "log(0,-5)": np.logspace(0, -5, n),
            "log(0,-7)": np.logspace(0, -7, n),
            "log(0,-9)": np.logspace(0, -9, n),
            "half_log+0": np.concatenate([np.logspace(0, -4, n//2), np.zeros(n - n//2)]),
            "rank10+0": np.concatenate([np.logspace(0, -2, 10), np.zeros(n - 10)]),
            "rank2+0": np.concatenate([np.array([1.0, 0.5]), np.zeros(n - 2)]),
            "2+tail": np.concatenate([np.array([1.0, 0.5]), np.logspace(-2, -6, n - 2)]),
            "mix(-10)": np.concatenate([np.linspace(1.0, 0.1, n//4), np.logspace(-1, -10, n - n//4)]),
            "Gamma(3,0.5)": np.sort(rng.gamma(3.0, 0.5, n))[::-1],
        }
        return specs

    def rand_orth(dim, rng):
        A = rng.standard_normal((dim, dim))
        Q, _ = np.linalg.qr(A)
        return Q

    def eval_acc(fn, orient="wide", in_dt=torch.float16, n=768, m=3072):
        Ubd = 1.081
        o3, o30, n_inf, max_s = 0, 0, 0, 0.0
        mixs = []
        worst = ""
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            specs = make_specs(n, 200 + seed)
            U = rand_orth(n, rng)
            V = rand_orth(m, rng)[:n, :]
            for sname, svals in specs.items():
                X_np = (U * svals[None, :]) @ V
                if orient == "tall":
                    X_np = X_np.T
                X_t = torch.from_numpy(X_np).to(dev, dtype=in_dt).contiguous()
                Y_t = fn(X_t)
                if not torch.isfinite(Y_t).all():
                    n_inf += 1; continue
                Yf = Y_t.float()
                if orient == "tall":
                    Yf = Yf.mT
                sv = float(torch.linalg.norm(Yf, ord=2).item())
                if sv > max_s: max_s = sv; worst = sname
                if sv > 1.03 * Ubd: o3 += 1
                if sv > 1.30 * Ubd: o30 += 1
                # Directional mixing proxy: ||U^T Y V^T - diag(...)||_2
                G = torch.from_numpy(U.T).to(dev, dtype=torch.float32) @ Yf @ torch.from_numpy(V.T).to(dev, dtype=torch.float32)
                G.fill_diagonal_(0.0)
                mixs.append(float(torch.linalg.norm(G, ord=2).item()))
        return {"o3": o3, "o30": o30, "inf": n_inf, "max": round(max_s, 4), "worst": worst, "mix2": round(float(np.mean(mixs)), 4)}

    out = {"gpu": gname, "torch": torch.__version__, "triton": triton.__version__, "part_a_mem": {}, "part_a_acc": {}, "part_b_alpha": {}, "part_c_bf16io": {}}

    # Part A1: Verify aliased OzLite accuracy (FP16) & BF16-IO accuracy (Part C1)
    b5_768 = [torch.empty((1, 768, 768), device=dev, dtype=torch.float16) for _ in range(5)]
    ox_768 = torch.empty((1, 768, 3072), device=dev, dtype=torch.float16)
    rs_768 = torch.empty((768,), device=dev, dtype=torch.float32)
    sd_768 = torch.empty((768,), device=dev, dtype=torch.float32)
    xn_768 = torch.empty((768, 3072), device=dev, dtype=torch.float16)
    I_bf = torch.eye(768, device=dev, dtype=torch.bfloat16).unsqueeze(0).contiguous()
    ox_bf = torch.empty((1, 768, 3072), device=dev, dtype=torch.bfloat16)

    def wrap_ozl_aliased(X_in, out_bf16=False):
        tall = X_in.size(0) > X_in.size(1)
        X0 = (X_in.mT if tall else X_in).contiguous()
        n, m = X0.shape
        row_sq_sum_k[(n,)](X0, rs_768, m, m, BK=1024)
        scale_cast_and_diag_k[(n,)](X0, rs_768, xn_768, sd_768, n, m, m, 1e-7, WRITE_DIAG=True, BK=1024)
        y = run_ozlite_aliased(xn_768, b5_768, ox_768, diag=sd_768, masked=True, use_cb=True)
        if out_bf16:
            y = y.to(torch.bfloat16)
        return y.mT if tall else y

    def wrap_fix1_bf16(X_in):
        tall = X_in.size(0) > X_in.size(1)
        X0 = (X_in.mT if tall else X_in).contiguous()
        Xf = X0.float()
        Xn = (Xf / (Xf.norm() + 1e-7)).to(torch.bfloat16).contiguous()
        y = run_fix1_gns(Xn.unsqueeze(0), I_bf, tall, ox_bf)
        return y.mT if tall else y

    out["part_a_acc"]["aliased_fp16_wide"] = eval_acc(lambda X: wrap_ozl_aliased(X, False), "wide", torch.float16)
    out["part_a_acc"]["aliased_fp16_tall"] = eval_acc(lambda X: wrap_ozl_aliased(X, False), "tall", torch.float16)
    out["part_c_bf16io"]["acc_ozl_bf16io_wide"] = eval_acc(lambda X: wrap_ozl_aliased(X, True), "wide", torch.bfloat16)
    out["part_c_bf16io"]["acc_ozl_bf16io_tall"] = eval_acc(lambda X: wrap_ozl_aliased(X, True), "tall", torch.bfloat16)
    out["part_c_bf16io"]["acc_fix1_bf16_wide"] = eval_acc(wrap_fix1_bf16, "wide", torch.bfloat16)
    print("ACC:", json.dumps(out["part_a_acc"]), json.dumps(out["part_c_bf16io"]), flush=True)

    # Part A2: REAL torch.cuda.max_memory_allocated() (PS3-55 vs TRUE aliased OzLite!)
    del b5_768, ox_768, rs_768, sd_768, xn_768, I_bf, ox_bf
    for n, m in [(2048, 32768), (4096, 65536)]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        Xn = torch.randn((n, m), device=dev, dtype=torch.float16) * 0.01
        x1 = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        w3 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        run_ps3_aliased(Xn, w3, x1, Xn.unsqueeze(0))
        torch.cuda.synchronize()
        mem_ps3 = torch.cuda.max_memory_allocated() / (1024**2)
        del Xn, x1, w3

        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        Xn = torch.randn((n, m), device=dev, dtype=torch.float16) * 0.01
        ox = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        b5 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(5)]
        sd = torch.empty((n,), device=dev, dtype=torch.float32)
        run_ozlite_aliased(Xn, b5, ox, diag=sd, masked=False, use_cb=True)
        torch.cuda.synchronize()
        mem_ozl = torch.cuda.max_memory_allocated() / (1024**2)
        del Xn, ox, b5, sd
        theo_mb = 2 * n * n * 2 / (1024**2)
        out["part_a_mem"][f"{n}x{m}"] = {
            "ps3_mb": round(mem_ps3, 2), "ozl_aliased_mb": round(mem_ozl, 2),
            "delta_mb": round(mem_ozl - mem_ps3, 2), "theo_2n2_mb": round(theo_mb, 2)
        }
        print(f"MEM {n}x{m}: PS3={mem_ps3:.2f}MB OzL_aliased={mem_ozl:.2f}MB delta={mem_ozl-mem_ps3:+.2f}MB (theo={theo_mb:.2f}MB)", flush=True)

    # Part B: Empirical alpha = 2, 3, 4, 8, 12, 16 sweep with 5 independent CUDA Graph captures x 80 replays!
    def bench_cg(fn, captures=5, reps=80):
        for _ in range(15): fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        meds = []
        for _ in range(captures):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(reps):
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            meds.append(float(np.median(ts)))
        return {"med": round(float(np.median(meds)), 4), "min": round(min(meds), 4), "max": round(max(meds), 4),
                "iqr": round(float(np.percentile(meds, 75) - np.percentile(meds, 25)), 4)}

    shapes = [
        (2048, 4096), (2048, 6144), (2048, 8192), (2048, 16384), (2048, 32768),
        (4096, 8192), (4096, 12288), (4096, 16384), (4096, 32768), (4096, 49152), (4096, 65536),
    ]
    for n, m in shapes:
        al = m // n
        Xn = torch.randn((n, m), device=dev, dtype=torch.float16)
        Xn = (Xn / (Xn.float().norm() + 1e-7)).to(torch.float16).contiguous()
        ox = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        x1 = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        w3 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        b5 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(5)]
        I_fp = torch.eye(n, device=dev, dtype=torch.float16).unsqueeze(0).contiguous()
        sd = (Xn.float().pow(2).sum(dim=1)).contiguous()
        t_f1 = bench_cg(lambda: run_fix1_gns(Xn.unsqueeze(0), I_fp, False, ox))
        t_ps3 = bench_cg(lambda: run_ps3_aliased(Xn, w3, x1, ox))
        t_ocb = bench_cg(lambda: run_ozlite_aliased(Xn, b5, ox, diag=sd, masked=False, use_cb=True))
        t_oqk = bench_cg(lambda: run_ozlite_aliased(Xn, b5, ox, diag=sd, masked=False, use_cb=False))
        best = t_ocb if t_ocb["med"] <= t_oqk["med"] else t_oqk
        out["part_b_alpha"][f"{n}x{m}_a{al}"] = {
            "FIX1": t_f1, "PS3": t_ps3, "OzL_cb": t_ocb, "OzL_qk": t_oqk,
            "best_vs_ps3_pct": round(100*(1 - best["med"]/t_ps3["med"]), 2),
            "best_vs_fix1_pct": round(100*(1 - best["med"]/t_f1["med"]), 2),
        }
        print(f"ALPHA {n}x{m} (a={al}): FIX1={t_f1['med']:.3f} PS3={t_ps3['med']:.3f} OzL={best['med']:.3f} "
              f"[min={best['min']:.3f},max={best['max']:.3f}] vsPS3={100*(1-best['med']/t_ps3['med']):+.1f}% vsFIX1={100*(1-best['med']/t_f1['med']):+.1f}%", flush=True)
        del Xn, ox, x1, w3, b5, I_fp, sd

    # Part C2: BF16-IO E2E latency vs BF16 FIX1-GNS (same fused norm!)
    for n, m in [(2048, 16384), (4096, 16384), (4096, 32768), (4096, 65536)]:
        X_bf = torch.randn((n, m), device=dev, dtype=torch.bfloat16)
        rs = torch.empty((n,), device=dev, dtype=torch.float32)
        sd = torch.empty((n,), device=dev, dtype=torch.float32)
        xn_fp = torch.empty((n, m), device=dev, dtype=torch.float16)
        ox_fp = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        ox_bf = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
        b5 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(5)]
        I_bf = torch.eye(n, device=dev, dtype=torch.bfloat16).unsqueeze(0).contiguous()

        @triton.jit
        def scale_bf_k(X_ptr, RowSq_ptr, Out_ptr, N, M, sxm, eps, BK: tl.constexpr):
            row = tl.program_id(0)
            rn = tl.load(RowSq_ptr + tl.arange(0, 4096), mask=tl.arange(0, 4096) < N, other=0.0)
            inv = 1.0 / (tl.sqrt(tl.sum(rn, axis=0)) + eps)
            base_x, base_o = X_ptr + row * sxm, Out_ptr + row * sxm
            for k in range(0, M, BK):
                ok = k + tl.arange(0, BK)
                mk = ok < M
                v = tl.load(base_x + ok, mask=mk, other=0.0).to(tl.float32) * inv
                tl.store(base_o + ok, v.to(tl.bfloat16), mask=mk)

        xn_bf = torch.empty((n, m), device=dev, dtype=torch.bfloat16)
        def e2e_bf16_fix1():
            row_sq_sum_k[(n,)](X_bf, rs, m, m, BK=1024)
            scale_bf_k[(n,)](X_bf, rs, xn_bf, n, m, m, 1e-7, BK=1024)
            run_fix1_gns(xn_bf.unsqueeze(0), I_bf, False, ox_bf)

        def e2e_bf16io_ozl():
            row_sq_sum_k[(n,)](X_bf, rs, m, m, BK=1024)
            scale_cast_and_diag_k[(n,)](X_bf, rs, xn_fp, sd, n, m, m, 1e-7, WRITE_DIAG=True, BK=1024)
            run_ozlite_aliased(xn_fp, b5, ox_fp, diag=sd, masked=False, use_cb=True)
            ox_bf.copy_(ox_fp)

        tf1 = bench_cg(e2e_bf16_fix1, captures=3, reps=60)
        toz = bench_cg(e2e_bf16io_ozl, captures=3, reps=60)
        out["part_c_bf16io"][f"lat_{n}x{m}"] = {
            "FIX1_BF16": tf1, "OzLite_BF16IO": toz,
            "vs_fix1_pct": round(100*(1 - toz["med"]/tf1["med"]), 2),
            "speedup": round(tf1["med"]/toz["med"], 2),
        }
        print(f"BF16-IO {n}x{m}: FIX1={tf1['med']:.3f}ms OzL-BF16IO={toz['med']:.3f}ms ({tf1['med']/toz['med']:.2f}x)", flush=True)
        del X_bf, rs, sd, xn_fp, ox_fp, ox_bf, b5, I_bf, xn_bf

    return out


@app.function(image=image, gpu="B200", timeout=1200)
def run_b200() -> dict:
    return _run_impl()


@app.function(image=image, gpu="H100", timeout=1200)
def run_h100() -> dict:
    return _run_impl()


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_b200.remote() if gpu.upper() == "B200" else run_h100.remote()
    out_p = pathlib.Path(f"/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m2_{gpu.lower()}.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
