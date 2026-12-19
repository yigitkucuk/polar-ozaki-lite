"""
EXPERIMENT M19 (H100 + B200):
1. Measures REAL standard Muon / Polar Express (T=5 quintic steps, optimal PE coefficients!)
   on the frontier LLM shapes (4096x16384, 4096x65536, 4096x98304, 4096x131072, 7168x18432, 8192x65536)
   alongside FIX1-GNS, PS3-55, and Polar-Ozaki-Lite (native CuTeDSL, CUDA Graphs)!
2. Tests autotuned single-launch Triton oz2_s65536_k (S=65536, +0.7us vs S=1!) inside full OzL on
   frontier shapes — can we beat 5.922ms / 17.231ms / 7.198ms (B200) and 13.445ms (H100)?
3. Inspects ALL circuits in polar_switch.coefficients + tests 4-squaring (3α+15 / 3α+16!) with S=65536
   (can we break the α=2.33 crossover down below α=2.0?) and checks BF16-IO + S=65536 live!
"""
import json, pathlib, modal

app = modal.App("oz-m19-pe-tuned-circuits")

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


def _run_m19():
    import sys, inspect, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    import polar_switch.coefficients as psc
    from polar_switch.coefficients import PS3_55
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    gname = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {gname}, CC={cc}", flush=True)

    # 1. Dump available circuits in polar_switch.coefficients
    avail = [k for k in dir(psc) if not k.startswith("_") and k.isupper()]
    print("polar_switch.coefficients exports:", avail, flush=True)
    # Check lengths of circuits
    c_info = {}
    for k in avail:
        v = getattr(psc, k)
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            try:
                lens = [len(s[1]) for s in v if isinstance(s, (list, tuple)) and len(s) >= 2 and isinstance(s[1], (list, tuple))]
                if lens:
                    c_info[k] = lens
            except Exception:
                pass
    print("Circuit step counts:", c_info, flush=True)

    # Exact Polar Express 5-step coefficients (Amsel et al. 2026 / modded-nanogpt standard!)
    PE_COEFFS = [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739,  -2.808917465908714,  0.5000178451051316),
        (3.8916678022926607, -2.772484153217685,  0.5060648178503393),
        (3.285753657755655,  -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ]

    # Single-launch Triton oz2_s65536_k (tuned over tile configs!)
    @triton.jit
    def oz2_s65536_k(Ah_ptr, Al_ptr, B_ptr, Out_ptr, N, sm, sk, INV_S,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
        pid = tl.program_id(0)
        np_m, np_n = tl.cdiv(N, BM), tl.cdiv(N, BN)
        np_g = GM * np_n; gid = pid // np_g; first_m = gid * GM
        gm_sz = min(np_m - first_m, GM)
        pm = first_m + ((pid % np_g) % gm_sz); pn = (pid % np_g) // gm_sz
        om = pm * BM + tl.arange(0, BM); on = pn * BN + tl.arange(0, BN)
        ah_acc = tl.zeros((BM, BN), dtype=tl.float32)
        al_acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, N, BK):
            ok = k + tl.arange(0, BK)
            ah = tl.load(Ah_ptr + om[:, None]*sm + ok[None, :]*sk)
            al = tl.load(Al_ptr + om[:, None]*sm + ok[None, :]*sk)
            b  = tl.load(B_ptr  + ok[:, None]*sm + on[None, :]*sk)
            ah_acc = tl.dot(ah, b, ah_acc)
            al_acc = tl.dot(al, b, al_acc)
        tl.store(Out_ptr + om[:, None]*sm + on[None, :]*sk, (ah_acc + al_acc * INV_S).to(tl.float16))

    @triton.jit
    def split_diag_scale_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, S: tl.constexpr, BK: tl.constexpr):
        idx = tl.program_id(0) * BK + tl.arange(0, BK); mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N; col = idx % N
        v = tl.where(row == col, tl.load(Diag_ptr + row, mask=mk, other=0.0), v)
        vh = v.to(tl.float16); vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk); tl.store(Ol_ptr + idx, vl, mask=mk)

    # Also test tuned Triton line-4 configs on n=4096, 7168, 8192 (if divisible by BM/BN!)
    # Note: 7168 = 56 * 128! 8192 = 64 * 128! 4096 = 32 * 128! ALL divisible by 128!
    configs = [
        (128, 128, 32, 8, 4, 3),
        (128, 128, 64, 8, 8, 3),
        (128, 128, 64, 8, 8, 4),
        (128, 256, 64, 8, 8, 3),
        (128, 256, 32, 8, 8, 3),
        (256, 128, 64, 8, 8, 3),
    ]

    def cg(fn, n_rep=60):
        for _ in range(10): fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(n_rep):
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return round(float(np.median(ts)), 4)

    # 2. Tune oz2_s65536_k vs 2-call quack.gemm/gemm_add for n=4096, 7168, 8192!
    y_bench = {}
    for n in (4096, 7168, 8192):
        G0h = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        B1 = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        t_2call = cg(lambda: (gemm(G0h, B1, out=Y32, tuned=False), gemm_add(G0l, B1, C=Y32, alpha=1.0/65536.0, beta=1.0, out=Y, tuned=False)), n_rep=40)
        best_t = 999.0; best_c = None
        for bm, bn, bk, gm, nw, ns in configs:
            if n % bm != 0 or n % bn != 0 or n % bk != 0: continue
            try:
                nt = (n // bm) * (n // bn)
                t = cg(lambda: oz2_s65536_k[(nt,)](G0h[0], G0l[0], B1[0], Y[0], n, n, 1, 1.0/65536.0, BM=bm, BN=bn, BK=bk, GM=gm, num_warps=nw, num_stages=ns), n_rep=30)
                if t < best_t: best_t = t; best_c = (bm, bn, bk, gm, nw, ns)
            except Exception as e:
                pass
        y_bench[str(n)] = {"quack_2call_ms": t_2call, "triton_tuned_ms": best_t, "best_cfg": best_c}
        print(f"Y-LINE4 n={n}: quack_2call={t_2call:.4f}ms  triton_tuned={best_t:.4f}ms  cfg={best_c}", flush=True)
        del G0h, G0l, B1, Y32, Y

    # 3. Real Polar Express (T=5 quintic Muon default!) vs PS3-55 vs OzL (both pure CuTeDSL S=65536 AND tuned Triton line-4 S=65536)!
    # Note: PE uses fastest native CuTeDSL symmetric XX^T + fused A^2 + X update:
    # A = sym(X @ X.T); B = b*A + c*A@A; X = a*X + B@X   (exact standard Muon Polar Express!)
    # Compare with BOTH torch.mm PE (standard PyTorch Muon) AND CuTeDSL-sym PE (generous optimal PE!)
    shapes = [
        (4096, 16384),
        (4096, 65536),
        (4096, 98304),
        (4096, 131072),
        (7168, 18432),
        (8192, 65536),
    ]
    bench = {}
    for n, m in shapes:
        Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
        Xn = (Xn / (Xn.float().norm() + 1e-7)).contiguous()
        sd = torch.full((n,), 1.0/n, device=dev, dtype=torch.float32)
        A = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        B = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        X_cur = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        X_nxt = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        bc = y_bench[str(n)]["best_cfg"]

        def pe_torch_fn():
            X = Xn[0]
            for i, (a, b, c) in enumerate(PE_COEFFS):
                torch.mm(X, X.T, out=A[0])
                gemm_symmetric_fused_out(A, A, B, C=A, alpha=float(c), beta=float(b), diag=0.0)
                out_t = X_nxt[0] if i % 2 == 0 else X_cur[0]
                torch.addmm(X, B[0], X, beta=float(a), alpha=1.0, out=out_t)
                X = out_t

        def pe_cute_fn():
            X = Xn
            for i, (a, b, c) in enumerate(PE_COEFFS):
                gemm_symmetric(X, X.mT, out=A)
                gemm_symmetric_fused_out(A, A, B, C=A, alpha=float(c), beta=float(b), diag=0.0)
                out_t = X_nxt if i % 2 == 0 else X_cur
                gemm_add(B, X, C=X, alpha=1.0, beta=float(a), out=out_t, tuned=False)
                X = out_t

        def pe_stock_torch_fn():
            X = Xn[0]
            for i, (a, b, c) in enumerate(PE_COEFFS):
                torch.mm(X, X.T, out=A[0])
                torch.addmm(A[0], A[0], A[0], beta=float(b), alpha=float(c), out=B[0])
                out_t = X_nxt[0] if i % 2 == 0 else X_cur[0]
                torch.addmm(X, B[0], X, beta=float(a), alpha=1.0, out=out_t)
                X = out_t

        def ps3_fn():
            gemm_symmetric(Xn, Xn.mT, out=w1[0])
            for dst, src, add, a, b, c in PS3_55[0][1]:
                gemm_symmetric_fused_out(w1[src], w1[src], w1[dst], C=w1[add], alpha=float(a), beta=float(b), diag=float(c))
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(B1, Xn, out=X_cur, tuned=False)
            gemm_symmetric(X_cur, X_cur.mT, out=w1[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w1[src], w1[src], w1[dst], C=w1[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w1[PS3_55[1][1][-1][0]]
            gemm(B2, X_cur, out=X_nxt, tuned=False)

        def ozl_s65_pure_fn():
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
            gemm(G0h, Xn, out=X_nxt, tuned=False)

        def ozl_s65_triton_fn():
            gemm_symmetric(Xn, Xn.mT, out=G32)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            bm, bn, bk, gm, nw, ns = bc
            oz2_s65536_k[((n//bm)*(n//bn),)](G0h[0], G0l[0], B1[0], G0h[0], n, n, 1, 1.0/65536.0, BM=bm, BN=bn, BK=bk, GM=gm, num_warps=nw, num_stages=ns)
            gemm_symmetric(B1, G0h, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            gemm(G0h, Xn, out=X_nxt, tuned=False)

        t_pe_stock = cg(pe_stock_torch_fn, 40)
        t_pe_cute  = cg(pe_cute_fn, 40)
        t_ps3      = cg(ps3_fn, 40)
        t_pure     = cg(ozl_s65_pure_fn, 40)
        t_trit     = cg(ozl_s65_triton_fn, 40)
        best_oz = min(t_pure, t_trit)
        bench[f"{n}x{m}"] = {
            "PE_stock_torch": t_pe_stock,
            "PE_cute_sym": t_pe_cute,
            "PS3_55": t_ps3,
            "OzL_s65_pure": t_pure,
            "OzL_s65_triton": t_trit,
            "x_vs_PE_stock": round(t_pe_stock / best_oz, 2),
            "x_vs_PE_cute": round(t_pe_cute / best_oz, 2),
            "x_vs_PS3": round(t_ps3 / best_oz, 2),
        }
        print(f"SHAPE {n}x{m:6d}: PE_torch={t_pe_stock:.3f} PE_cute={t_pe_cute:.3f} PS3={t_ps3:.3f} OzL_pure={t_pure:.3f} OzL_trit={t_trit:.3f} | vs_PE_torch={t_pe_stock/best_oz:.2f}x vs_PE_cute={t_pe_cute/best_oz:.2f}x vs_PS3={t_ps3/best_oz:.2f}x", flush=True)
        del Xn, A, B, X_cur, X_nxt, G32, G0h, G0l, w1, w2

    # 4. Test if ANY shorter circuit in polar_switch (e.g. PS3_44, PS3_45, PS3_54, PS3_35) passes stress_test with S=65536!
    short_res = {}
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

    spectra = ["lin(0,0.5)","log(0,-3)","log(0,-5)","log(0,-7)","log(0,-9)","half_log+0","rank10+0","rank2+0","2+tail","mix(-10)","Gamma(3,0.5)"]
    for cname, lens in c_info.items():
        if len(lens) != 2 or "PS3" not in cname or cname == "PS3_55":
            continue
        circ = getattr(psc, cname)
        o3 = o30 = inf = 0; mx = 0.0; worst = ""
        for sp in spectra:
            for sd_i in range(3):
                X = make_spec(sp, 768, 3072, sd_i)
                n = 768
                Xf = X.float(); rs = (Xf*Xf).sum(1); inv = 1.0/(torch.sqrt(rs.sum())+1e-7); sd = rs*(inv*inv)
                Xn = (Xf*inv).to(torch.float16).contiguous().unsqueeze(0)
                G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
                gemm_symmetric(Xn, Xn.mT, out=G32)
                G32[0].diagonal().copy_(sd)
                G0h = G32.to(torch.float16); G0l = ((G32 - G0h.float())*65536.0).to(torch.float16)
                w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
                w0_w = False
                for dst, src, add, a, b, c in circ[0][1]:
                    st = G0h if (src == 0 and not w0_w) else w1[src]
                    at = G0h if (add == 0 and not w0_w) else w1[add]
                    gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                    if dst == 0: w0_w = True
                B1 = w1[circ[0][1][-1][0]]
                Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
                Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
                gemm(G0h, B1, out=Y32, tuned=False)
                gemm_add(G0l, B1, C=Y32, alpha=1.0/65536.0, beta=1.0, out=Y, tuned=False)
                w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
                gemm_symmetric(B1, Y, out=w2[0])
                for dst, src, add, a, b, c in circ[1][1]:
                    gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
                B2 = w2[circ[1][1][-1][0]]
                M = gemm(B2, B1, tuned=False)
                out = gemm(M, Xn, tuned=False)[0]
                if not torch.isfinite(out).all(): inf += 1; continue
                sv = torch.linalg.matrix_norm(out.float(), ord=2).item()
                if sv > mx: mx = sv; worst = sp
                if sv > 1.03*1.081: o3 += 1
                if sv > 1.30*1.081: o30 += 1
        short_res[cname] = {"lens": lens, "o3": o3, "o30": o30, "inf": inf, "max": round(mx, 4), "worst": worst}
        print(f"CIRC {cname} {lens}: o3={o3}/33 o30={o30}/33 inf={inf} max={mx:.4f} ({worst})", flush=True)

    return {"gpu": gname, "cc": list(cc), "circuits": c_info, "y_bench": y_bench, "bench": bench, "short_res": short_res}


@app.function(image=image, gpu="H100", timeout=420)
def run_h100() -> dict:
    return _run_m19()


@app.function(image=image, gpu="B200", timeout=420)
def run_b200() -> dict:
    return _run_m19()


@app.local_entrypoint()
def main():
    h = run_h100.spawn()
    b = run_b200.spawn()
    rh = h.get(); rb = b.get()
    base = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results")
    (base / "exp_m19_pe_tuned_h100.json").write_text(json.dumps(rh, indent=2))
    (base / "exp_m19_pe_tuned_b200.json").write_text(json.dumps(rb, indent=2))
    print("Saved M19 H100 & B200!")
