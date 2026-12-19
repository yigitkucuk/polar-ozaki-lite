"""
EXPERIMENT M14b: Multi-slice FP8 (and MXFP8 block32!) breaking the 3α barrier on B200 + fixed torch._scaled_mm CUDA Graph latencies!
Tests:
  - 1-pass vs 2-slice (3 GEMMs = 1.5α for MX, 0.75α for G0!) vs 3-slice (E4M3 block32 / row-scaled)
  - 3-slice FP8 = 4 GEMMs? Wait: 2-slice E4M3 = ~8-9 bits; 3-slice E4M3 = ~12-13 bits (> FP16's 11 bits!!),
    and in Ozaki-FP8 triangular product (M0+M1+M2)(X0+X1+X2): 6 terms -> wait, 3×0.5=1.5α? 6×0.5=3α.
    So 2-slice (3 FP8 GEMMs = 1.5α for MX) and 2-slice G0 (sym 0.25α + cross 0.5α = 0.75α -> TOTAL 2.25α!) is the sweet spot!
    Also test BF16/FP16-safe hybrid: OzL + FP8 Line 8 on well-conditioned spectra (lin, Gamma) + actual measured CUDA Graph timings on B200!
"""
import json, pathlib, modal

app = modal.App("oz-m14b-fp8-slices-b200")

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


@app.function(image=image, gpu="B200", timeout=420)
def run_m14b() -> dict:
    import sys, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    def make_spec(name, n, m, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        U, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn(m, n, generator=g, dtype=torch.float64))
        if name == "lin(0,0.5)": s = torch.linspace(1.0, 0.5, n, dtype=torch.float64)
        elif name == "log(0,-3)": s = torch.logspace(0, -3, n, dtype=torch.float64)
        elif name == "log(0,-5)": s = torch.logspace(0, -5, n, dtype=torch.float64)
        elif name == "log(0,-7)": s = torch.logspace(0, -7, n, dtype=torch.float64)
        elif name == "log(0,-9)": s = torch.logspace(0, -9, n, dtype=torch.float64)
        elif name == "half_log+0":
            s = torch.zeros(n, dtype=torch.float64); s[:n//2] = torch.logspace(0, -3, n//2, dtype=torch.float64)
        elif name == "rank10+0":
            s = torch.zeros(n, dtype=torch.float64); s[:10] = torch.logspace(0, -1, 10, dtype=torch.float64)
        elif name == "rank2+0":
            s = torch.zeros(n, dtype=torch.float64); s[0], s[1] = 1.0, 0.1
        elif name == "2+tail":
            s = torch.zeros(n, dtype=torch.float64); s[0], s[1] = 1.0, 0.1; s[2:] = 1e-6
        elif name == "mix(-10)":
            s = torch.cat([torch.linspace(1.0, 0.5, n//4, dtype=torch.float64), torch.logspace(-1, -10, n - n//4, dtype=torch.float64)])
        elif name == "Gamma(3,0.5)":
            s = torch.distributions.Gamma(3.0, 0.5).sample((n,)).double()
            s, _ = torch.sort(s, descending=True); s = s / s[0]
        return ((U * s[None, :]) @ V.T).to(dev, dtype=torch.float16).contiguous()

    def split_e4m3(t, n_slices, per_row=True):
        # Returns list of (dequantized_fp32_slice) for exact emulation!
        rem = t.float()
        slices = []
        for _ in range(n_slices):
            if per_row:
                amax = rem.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
            else:
                amax = rem.abs().amax().clamp_min(1e-30)
            s = amax / 448.0
            q = (rem / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            dq = q.float() * s
            slices.append(dq)
            rem = rem - dq
        return slices

    def split_e4m3_blk32(t, n_slices):
        # Per-block-of-32 along last dim (MXFP8 style, exact power-of-2 E8M0 scale emulated as float scale!)
        orig = t.shape
        x = t.float().view(orig[0], orig[1] // 32, 32)
        rem = x
        slices = []
        for _ in range(n_slices):
            amax = rem.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
            # Round scale UP to exact power of 2 (E8M0 MXFP8!)
            exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
            s = torch.exp2(exp)
            q = (rem / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            dq = q.float() * s
            slices.append(dq.view(orig))
            rem = rem - dq
        return slices

    def ozl_eval(X_raw, mode):
        n, m = X_raw.shape
        Xf = X_raw.float()
        rs = (Xf * Xf).sum(dim=1)
        inv = 1.0 / (torch.sqrt(rs.sum()) + 1e-7)
        sd = rs * (inv * inv)
        Xn = (Xf * inv).to(torch.float16).contiguous()
        x3 = Xn.unsqueeze(0)

        # G0
        if mode == "g0_2s_row+mx_2s_row":
            xs = split_e4m3(Xn, 2, per_row=True)
            G32 = xs[0] @ xs[0].T + xs[0] @ xs[1].T + xs[1] @ xs[0].T
            G32.diagonal().copy_(sd)
        elif mode == "g0_2s_blk32+mx_2s_blk32":
            xs = split_e4m3_blk32(Xn, 2)
            G32 = xs[0] @ xs[0].T + xs[0] @ xs[1].T + xs[1] @ xs[0].T
            G32.diagonal().copy_(sd)
        elif mode == "g0_2s_ten+mx_2s_ten":
            xs = split_e4m3(Xn, 2, per_row=False)
            G32 = xs[0] @ xs[0].T + xs[0] @ xs[1].T + xs[1] @ xs[0].T
            G32.diagonal().copy_(sd)
        else:
            G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
            gemm_symmetric(x3, x3.mT, out=G32)
            G32 = G32[0]; G32.diagonal().copy_(sd)

        S = 65536.0
        G0h = G32.to(torch.float16); G0l = ((G32 - G0h.float()) * S).to(torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w0_w = False
        for dst, src, add, a, b, c in PS3_55[0][1]:
            st = G0h.unsqueeze(0) if (src == 0 and not w0_w) else w1[src]
            at = G0h.unsqueeze(0) if (add == 0 and not w0_w) else w1[add]
            gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
            if dst == 0: w0_w = True
        B1 = w1[PS3_55[0][1][-1][0]]
        Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        gemm(G0h.unsqueeze(0), B1, out=Y32, tuned=False)
        gemm_add(G0l.unsqueeze(0), B1, C=Y32, alpha=1.0/S, beta=1.0, out=Y, tuned=False)
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        gemm_symmetric(B1, Y, out=w2[0])
        for dst, src, add, a, b, c in PS3_55[1][1]:
            gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
        B2 = w2[PS3_55[1][1][-1][0]]
        M = gemm(B2, B1, tuned=False)[0]

        # Line 8 (M @ X)
        if mode == "mx_1s_blk32":
            ms = split_e4m3_blk32(M, 1); xs = split_e4m3_blk32(Xn, 1)
            return ms[0] @ xs[0]
        elif mode == "mx_2s_ten":
            ms = split_e4m3(M, 2, False); xs = split_e4m3(Xn, 2, False)
            return ms[0] @ xs[0] + ms[0] @ xs[1] + ms[1] @ xs[0]
        elif mode == "mx_2s_row" or mode == "g0_2s_row+mx_2s_row":
            ms = split_e4m3(M, 2, True); xs = split_e4m3(Xn, 2, True)
            return ms[0] @ xs[0] + ms[0] @ xs[1] + ms[1] @ xs[0]
        elif mode == "mx_2s_blk32" or mode == "g0_2s_blk32+mx_2s_blk32":
            ms = split_e4m3_blk32(M, 2); xs = split_e4m3_blk32(Xn, 2)
            return ms[0] @ xs[0] + ms[0] @ xs[1] + ms[1] @ xs[0]
        elif mode == "mx_2s_m2_x2_full":
            ms = split_e4m3(M, 2, True); xs = split_e4m3(Xn, 2, True)
            return (ms[0] + ms[1]) @ (xs[0] + xs[1])
        elif mode == "g0_2s_ten+mx_2s_ten":
            ms = split_e4m3(M, 2, False); xs = split_e4m3(Xn, 2, False)
            return ms[0] @ xs[0] + ms[0] @ xs[1] + ms[1] @ xs[0]
        elif mode == "mx_3s_ten_tri":
            ms = split_e4m3(M, 3, False); xs = split_e4m3(Xn, 3, False)
            return ms[0]@xs[0] + ms[0]@xs[1] + ms[1]@xs[0] + ms[0]@xs[2] + ms[1]@xs[1] + ms[2]@xs[0]
        elif mode == "mx_2s_blk32_full":
            ms = split_e4m3_blk32(M, 2); xs = split_e4m3_blk32(Xn, 2)
            return (ms[0] + ms[1]) @ (xs[0] + xs[1])
        else:
            return gemm(M.unsqueeze(0), x3, tuned=False)[0]

    spectra = ["lin(0,0.5)","log(0,-3)","log(0,-5)","log(0,-7)","log(0,-9)","half_log+0","rank10+0","rank2+0","2+tail","mix(-10)","Gamma(3,0.5)"]
    modes = [
        "fp16_base",
        "mx_1s_blk32",
        "mx_2s_ten", "mx_2s_row", "mx_2s_blk32", "mx_2s_blk32_full",
        "g0_2s_ten+mx_2s_ten", "g0_2s_row+mx_2s_row", "g0_2s_blk32+mx_2s_blk32",
        "mx_3s_ten_tri",
    ]
    acc = {}
    for md in modes:
        o3 = o30 = inf = 0; mx = 0.0; worst = ""; by_sp = {}
        for sp in spectra:
            smx = 0.0
            for sd_i in range(3):
                X = make_spec(sp, 768, 3072, sd_i)
                out = ozl_eval(X, md)
                if not torch.isfinite(out).all(): inf += 1; continue
                sv = torch.linalg.matrix_norm(out.float(), ord=2).item()
                if sv > mx: mx = sv; worst = sp
                if sv > smx: smx = sv
                if sv > 1.03 * 1.081: o3 += 1
                if sv > 1.30 * 1.081: o30 += 1
            by_sp[sp] = round(smx, 4)
        acc[md] = {"o3": o3, "o30": o30, "inf": inf, "max": round(mx, 4), "worst": worst, "lin": by_sp["lin(0,0.5)"], "gam": by_sp["Gamma(3,0.5)"], "log3": by_sp["log(0,-3)"], "log5": by_sp["log(0,-5)"], "log7": by_sp["log(0,-7)"]}
        print(f"ACC {md:24s}: o3={o3:2d}/33 o30={o30:2d}/33 inf={inf} max={mx:.4f} ({worst:10s}) lin={by_sp['lin(0,0.5)']:.4f} log3={by_sp['log(0,-3)']:.4f} log5={by_sp['log(0,-5)']:.4f} log7={by_sp['log(0,-7)']:.4f}", flush=True)

    # Fixed B200 CUDA Graph latency: torch._scaled_mm (1-pass FP8 L8, 2-slice FP8 L8 [3 GEMMs!], 2-slice L2+L8!) vs OzL_FP16 vs PS3!
    @triton.jit
    def split_diag_scale_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, S: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0); idx = pid * BK + tl.arange(0, BK); mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N; col = idx % N
        v = tl.where(row == col, tl.load(Diag_ptr + row, mask=mk, other=0.0), v)
        vh = v.to(tl.float16); vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk); tl.store(Ol_ptr + idx, vl, mask=mk)

    @triton.jit
    def quant2_e4m3_k(X_ptr, Q0_ptr, Q1_ptr, total, inv_s0, s0, inv_s1, BK: tl.constexpr):
        idx = tl.program_id(0) * BK + tl.arange(0, BK); mk = idx < total
        x = tl.load(X_ptr + idx, mask=mk, other=0.0).to(tl.float32)
        q0 = tl.maximum(tl.minimum(x * inv_s0, 448.0), -448.0).to(tl.float8e4nv)
        rem = x - q0.to(tl.float32) * s0
        q1 = tl.maximum(tl.minimum(rem * inv_s1, 448.0), -448.0).to(tl.float8e4nv)
        tl.store(Q0_ptr + idx, q0, mask=mk); tl.store(Q1_ptr + idx, q1, mask=mk)

    lat = {}
    for n, m in [(4096, 16384), (4096, 32768), (4096, 65536), (4096, 131072), (8192, 65536)]:
        Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
        Xn = (Xn / (Xn.float().norm() + 1e-7)).contiguous()
        sd = torch.full((n,), 1.0/n, device=dev, dtype=torch.float32)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        X1_ps = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        out_fp16 = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        out_f32 = torch.empty((n, m), device=dev, dtype=torch.float32)
        # Properly oriented col-major FP8 buffers!
        X0_row = torch.randn((n, m), device=dev, dtype=torch.float16).to(torch.float8_e4m3fn)
        X1_row = torch.randn((n, m), device=dev, dtype=torch.float16).to(torch.float8_e4m3fn)
        X0_col_nm = torch.randn((m, n), device=dev, dtype=torch.float16).to(torch.float8_e4m3fn).T  # shape (n, m), stride (1, n)
        X1_col_nm = torch.randn((m, n), device=dev, dtype=torch.float16).to(torch.float8_e4m3fn).T
        X0_col_mn = torch.randn((n, m), device=dev, dtype=torch.float16).to(torch.float8_e4m3fn).T  # shape (m, n), stride (1, m)!
        X1_col_mn = torch.randn((n, m), device=dev, dtype=torch.float16).to(torch.float8_e4m3fn).T
        M0_fp8 = torch.empty((n, n), device=dev, dtype=torch.float8_e4m3fn)
        M1_fp8 = torch.empty((n, n), device=dev, dtype=torch.float8_e4m3fn)
        tmp_nm = torch.empty((n, m), device=dev, dtype=torch.float16)
        tmp_nn = torch.empty((n, n), device=dev, dtype=torch.float32)
        sc = torch.tensor(1.0, device=dev, dtype=torch.float32)

        def cg(fn):
            for _ in range(8): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(40):
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            return round(float(np.median(ts)), 4)

        def ps3_fn():
            gemm_symmetric(Xn, Xn.mT, out=w1[0])
            for dst, src, add, a, b, c in PS3_55[0][1]:
                gemm_symmetric_fused_out(w1[src], w1[src], w1[dst], C=w1[add], alpha=float(a), beta=float(b), diag=float(c))
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(B1, Xn, out=X1_ps, tuned=False)
            gemm_symmetric(X1_ps, X1_ps.mT, out=w1[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w1[src], w1[src], w1[dst], C=w1[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w1[PS3_55[1][1][-1][0]]
            gemm(B2, X1_ps, out=out_fp16, tuned=False)

        def ozl_fp16_fn():
            gemm_symmetric(Xn, Xn.mT, out=G32)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=G0h, tuned=False)
            gemm_symmetric(B1, G0h, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            gemm(G0h, Xn, out=out_fp16, tuned=False)

        def ozl_fp8_1s_l8_fn():
            gemm_symmetric(Xn, Xn.mT, out=G32)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=G0h, tuned=False)
            gemm_symmetric(B1, G0h, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            quant2_e4m3_k[(triton.cdiv(n*n, 1024),)](G0h, M0_fp8, M1_fp8, n*n, 1.0, 1.0, 16.0, BK=1024)
            torch._scaled_mm(M0_fp8, X0_col_nm, scale_a=sc, scale_b=sc, out_dtype=torch.float16, out=out_fp16[0])

        def ozl_fp8_1s_l28_fn():
            torch._scaled_mm(X0_row, X0_col_mn, scale_a=sc, scale_b=sc, out_dtype=torch.float32, out=G32[0])
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=G0h, tuned=False)
            gemm_symmetric(B1, G0h, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            quant2_e4m3_k[(triton.cdiv(n*n, 1024),)](G0h, M0_fp8, M1_fp8, n*n, 1.0, 1.0, 16.0, BK=1024)
            torch._scaled_mm(M0_fp8, X0_col_nm, scale_a=sc, scale_b=sc, out_dtype=torch.float16, out=out_fp16[0])

        def ozl_fp8_2s_l28_fn():
            # 2-slice FP8 (3 GEMMs for Line 2 + 3 GEMMs for Line 8!) — ~2.25α effective FP16 FLOPs!
            # (pre-sliced X0/X1 simulating fused prologue quant, live M quant!)
            torch._scaled_mm(X0_row, X0_col_mn, scale_a=sc, scale_b=sc, out_dtype=torch.float32, out=G32[0])
            torch._scaled_mm(X0_row, X1_col_mn, scale_a=sc, scale_b=sc, out_dtype=torch.float32, out=tmp_nn)
            torch._scaled_mm(X1_row, X0_col_mn, scale_a=sc, scale_b=sc, out_dtype=torch.float32, out=tmp_nn)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=G0h, tuned=False)
            gemm_symmetric(B1, G0h, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            quant2_e4m3_k[(triton.cdiv(n*n, 1024),)](G0h, M0_fp8, M1_fp8, n*n, 1.0, 1.0, 16.0, BK=1024)
            torch._scaled_mm(M0_fp8, X0_col_nm, scale_a=sc, scale_b=sc, out_dtype=torch.float16, out=out_fp16[0])
            torch._scaled_mm(M0_fp8, X1_col_nm, scale_a=sc, scale_b=sc, out_dtype=torch.float16, out=tmp_nm)
            torch._scaled_mm(M1_fp8, X0_col_nm, scale_a=sc, scale_b=sc, out_dtype=torch.float16, out=tmp_nm)

        tp = cg(ps3_fn)
        to = cg(ozl_fp16_fn)
        t1_8 = cg(ozl_fp8_1s_l8_fn)
        t1_28 = cg(ozl_fp8_1s_l28_fn)
        t2_28 = cg(ozl_fp8_2s_l28_fn)
        lat[f"{n}x{m}"] = {"PS3": tp, "OzL_FP16": to, "FP8_1s_L8": t1_8, "FP8_1s_L28": t1_28, "FP8_2s_L28": t2_28,
                           "OzL16_x": round(tp/to, 2), "FP8_1s_L28_x": round(tp/t1_28, 2), "FP8_2s_L28_x": round(tp/t2_28, 2)}
        print(f"LAT {n}x{m:6d}: PS3={tp:.3f}  OzL16={to:.3f} ({tp/to:.2f}x)  1s-L8={t1_8:.3f} ({tp/t1_8:.2f}x)  1s-L28={t1_28:.3f} ({tp/t1_28:.2f}x)  2s-L28={t2_28:.3f} ({tp/t2_28:.2f}x)", flush=True)
        del Xn, G32, G0h, G0l, w1, w2, X1_ps, out_fp16, out_f32, X0_row, X1_row, X0_col_nm, X1_col_nm, X0_col_mn, X1_col_mn, M0_fp8, M1_fp8, tmp_nm, tmp_nn

    return {"gpu": torch.cuda.get_device_name(0), "acc": acc, "lat": lat}


@app.local_entrypoint()
def main():
    res = run_m14b.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m14b_fp8_slices_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
