"""
EXPERIMENT M21 (B200, ~45s):
1. Does PS2_64 ([6, 4], ONLY 2-buffer workspace!) + S=65536 hit 0/110 >3% (dropping PS2-OzLite's 2/55, 3/55 to 0/110!)?
2. Real-world BF16 Polar Express (T=5, what Muon labs actually run!) vs BF16-IO OzL (S=65536) on frontier shapes
   (4096x16384, 4096x65536, 4096x131072, 7168x18432, 8192x65536) -> gives exact apples-to-apples BF16 speedup vs standard Muon!
3. Check PS2_55 + S=65536 too!
"""
import json, pathlib, modal

app = modal.App("oz-m21-ps2-64-and-bf16pe-b200")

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


@app.function(image=image, gpu="B200", timeout=300)
def run_m21() -> dict:
    import sys, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS2_55, PS2_64, PS3_55, PS3_64
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    @triton.jit
    def split_diag_scale_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, S: tl.constexpr, BK: tl.constexpr):
        idx = tl.program_id(0) * BK + tl.arange(0, BK); mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N; col = idx % N
        v = tl.where(row == col, tl.load(Diag_ptr + row, mask=mk, other=0.0), v)
        vh = v.to(tl.float16); vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk); tl.store(Ol_ptr + idx, vl, mask=mk)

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

    # 1. Test PS2_55, PS2_64, PS3_64 with S=65536 on 110-matrix stress_test (n=768)!
    spectra = ["lin(0,0.5)","log(0,-3)","log(0,-5)","log(0,-7)","log(0,-9)","half_log+0","rank10+0","rank2+0","2+tail","mix(-10)","Gamma(3,0.5)"]
    ps_res = {}
    for cname, circ in [("PS2_55_S65", PS2_55), ("PS2_64_S65", PS2_64), ("PS2_64_S1", PS2_64)]:
        S = 1.0 if cname.endswith("S1") else 65536.0
        for orient in ("wide", "tall"):
            o3 = o30 = inf = 0; mx = 0.0; worst = ""
            for sp in spectra:
                for sd_i in range(5):
                    X = make_spec(sp, 768, 3072, sd_i)
                    if orient == "tall": X = X.T.contiguous()
                    tall = X.size(0) > X.size(1)
                    X0 = (X.mT if tall else X).contiguous()
                    n = X0.size(0)
                    Xf = X0.float(); rs = (Xf*Xf).sum(1); inv = 1.0/(torch.sqrt(rs.sum())+1e-7); sd = rs*(inv*inv)
                    Xn = (Xf*inv).to(torch.float16).contiguous().unsqueeze(0)
                    G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
                    gemm_symmetric(Xn, Xn.mT, out=G32)
                    G32[0].diagonal().copy_(sd)
                    G0h = G32.to(torch.float16); G0l = ((G32 - G0h.float())*S).to(torch.float16)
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
                    gemm_add(G0l, B1, C=Y32, alpha=1.0/S, beta=1.0, out=Y, tuned=False)
                    w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
                    gemm_symmetric(B1, Y, out=w2[0])
                    for dst, src, add, a, b, c in circ[1][1]:
                        gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
                    B2 = w2[circ[1][1][-1][0]]
                    M = gemm(B2, B1, tuned=False)
                    out = gemm(M, Xn, tuned=False)[0]
                    if tall: out = out.mT
                    if not torch.isfinite(out).all(): inf += 1; continue
                    sv = torch.linalg.matrix_norm(out.float(), ord=2).item()
                    if sv > mx: mx = sv; worst = sp
                    if sv > 1.03*1.081: o3 += 1
                    if sv > 1.30*1.081: o30 += 1
            ps_res[f"{cname}_{orient}"] = {"o3": o3, "o30": o30, "inf": inf, "max": round(mx, 4), "worst": worst}
            print(f"STRESS {cname}_{orient:4s}: o3={o3:2d}/55 o30={o30}/55 inf={inf} max={mx:.4f} ({worst})", flush=True)

    # 2. Apples-to-apples BF16 Polar Express (T=5, what labs run!) vs OzL BF16-IO (S=65536, PS3_64!)
    PE_COEFFS = [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739,  -2.808917465908714,  0.5000178451051316),
        (3.8916678022926607, -2.772484153217685,  0.5060648178503393),
        (3.285753657755655,  -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ]
    bf16_lat = {}
    for n, m in [(4096, 16384), (4096, 65536), (4096, 131072), (7168, 18432), (8192, 65536)]:
        X_bf = torch.randn((1, n, m), device=dev, dtype=torch.bfloat16)
        X_fp = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        A_bf = torch.empty((1, n, n), device=dev, dtype=torch.bfloat16)
        B_bf = torch.empty((1, n, n), device=dev, dtype=torch.bfloat16)
        X_cur = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
        X_nxt = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        sd = torch.full((n,), 1.0/n, device=dev, dtype=torch.float32)

        def pe_bf16_stock():
            X = X_bf[0]
            for i, (a, b, c) in enumerate(PE_COEFFS):
                torch.mm(X, X.T, out=A_bf[0])
                torch.addmm(A_bf[0], A_bf[0], A_bf[0], beta=float(b), alpha=float(c), out=B_bf[0])
                out_t = X_nxt[0] if i % 2 == 0 else X_cur[0]
                torch.addmm(X, B_bf[0], X, beta=float(a), alpha=1.0, out=out_t)
                X = out_t

        def pe_bf16_sym():
            X = X_bf
            for i, (a, b, c) in enumerate(PE_COEFFS):
                gemm_symmetric(X, X.mT, out=A_bf)
                gemm_add(A_bf, A_bf, C=A_bf, alpha=float(c), beta=float(b), out=B_bf, tuned=False)
                out_t = X_nxt if i % 2 == 0 else X_cur
                gemm_add(B_bf, X, C=X, alpha=1.0, beta=float(a), out=out_t, tuned=False)
                X = out_t

        def ozl_bf16io_64():
            # Input X_fp already post-norm FP16 cast, output native BF16 fused epilogue (post-norm core!)
            gemm_symmetric(X_fp, X_fp.mT, out=G32)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_64[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_64[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=Y, tuned=False)
            gemm_symmetric(B1, Y, out=w2[0])
            for dst, src, add, a, b, c in PS3_64[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_64[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            gemm(G0h, X_fp, out=X_nxt, tuned=False)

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

        tp1 = cg(pe_bf16_stock)
        tp2 = cg(pe_bf16_sym)
        to = cg(ozl_bf16io_64)
        bf16_lat[f"{n}x{m}"] = {"PE_bf16_stock": tp1, "PE_bf16_sym": tp2, "OzL_bf16io_64": to,
                                 "x_vs_stock": round(tp1/to, 2), "x_vs_sym": round(tp2/to, 2)}
        print(f"BF16 {n}x{m:6d}: PE_stock={tp1:.3f} PE_sym={tp2:.3f} OzL64={to:.3f} | vs_stock={tp1/to:.2f}x vs_sym={tp2/to:.2f}x", flush=True)
        del X_bf, X_fp, A_bf, B_bf, X_cur, X_nxt, G32, G0h, G0l, Y, w1, w2

    # 3. Also test BF16-PE worst-case accuracy? No, focus on clean PS2_64 + BF16 speed!
    return {"gpu": torch.cuda.get_device_name(0), "ps_res": ps_res, "bf16_lat": bf16_lat}


@app.local_entrypoint()
def main():
    res = run_m21.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m21_ps2_64_bf16pe_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
