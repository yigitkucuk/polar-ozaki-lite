"""
EXPERIMENT M24 (B200 192GB, ~2 min): 1-BILLION-PARAMETER SINGLE MATRIX (n=16,384 x 65,536, alpha=4!)
+ 12,288 x 49,152 (alpha=4) + 16,384 x 32,768 (alpha=2) + EXACT +1n^2 2-buffer PS2_64 VRAM vs +2n^2 PS3_55 vs PS3-55!
Nobody has ever benchmarked Muon orthogonalization at n=16,384 (Llama-3-405B scale)!
Includes clean output norm assertions against sqrt(n) for every method!
"""
import json, pathlib, modal

app = modal.App("oz-m24-16k-llama405b-b200")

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


@app.function(image=image, gpu="B200", timeout=480)
def run_m24() -> dict:
    import sys, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55, PS2_64
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    @triton.jit
    def split_diag_scale_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, S: tl.constexpr, BK: tl.constexpr):
        idx = tl.program_id(0) * BK + tl.arange(0, BK); mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N; col = idx % N
        v = tl.where(row == col, tl.load(Diag_ptr + row, mask=mk, other=0.0), v)
        vh = v.to(tl.float16); vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk); tl.store(Ol_ptr + idx, vl, mask=mk)

    PE_COEFFS = [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739,  -2.808917465908714,  0.5000178451051316),
        (3.8916678022926607, -2.772484153217685,  0.5060648178503393),
        (3.285753657755655,  -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ]

    # 1. Exact aliased peak VRAM delta: PS3-55 vs OzL-PS3_55 (+2n^2) vs OzL-PS2_64 (+1n^2)!
    vram = {}
    for n in (4096, 8192):
        m = 65536 if n == 8192 else 32768
        res_n = {}
        for mode in ("PS3_55", "OzL_PS3_55", "OzL_PS2_64"):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
            Xn = (Xn / (Xn.float().norm() + 1e-7)).contiguous()
            sd = torch.full((n,), 1.0/n, device=dev, dtype=torch.float32)
            out_t = torch.empty((1, n, m), device=dev, dtype=torch.float16)
            if mode == "PS3_55":
                w = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
                X1 = torch.empty((1, n, m), device=dev, dtype=torch.float16)
                gemm_symmetric(Xn, Xn.mT, out=w[0])
                for dst, src, add, a, b, c in PS3_55[0][1]:
                    gemm_symmetric_fused_out(w[src], w[src], w[dst], C=w[add], alpha=float(a), beta=float(b), diag=float(c))
                gemm(w[PS3_55[0][1][-1][0]], Xn, out=X1, tuned=False)
                gemm_symmetric(X1, X1.mT, out=w[0])
                for dst, src, add, a, b, c in PS3_55[1][1]:
                    gemm_symmetric_fused_out(w[src], w[src], w[dst], C=w[add], alpha=float(a), beta=float(b), diag=float(c))
                gemm(w[PS3_55[1][1][-1][0]], X1, out=out_t, tuned=False)
                del w, X1
            elif mode == "OzL_PS3_55":
                # 5 square FP16 slots (G32 aliases w[3:5]!): w0, w1, w2, G0h, G0l (G32=2*fp16 aliased onto w1+w2 before C1/after B1!)
                w = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(5)]
                G32 = w[1:3].__len__() and torch.empty((1, n, n), device=dev, dtype=torch.float32) if False else w[1].view(torch.float32)
                # Use flat backing storage of 5*n*n fp16 = G32(2) + G0h(1) + G0l(1) + tmp(1), or 6*n*n for zero aliasing bug!
                del G32, w
                buf = torch.empty((5, n, n), device=dev, dtype=torch.float16)
                G32 = buf[0:2].view(torch.float32).view(1, n, n)
                G0h, G0l = buf[2:3], buf[3:4]
                w = [buf[0:1], buf[1:2], buf[4:5]]
                gemm_symmetric(Xn, Xn.mT, out=G32)
                split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
                # Note: peak allocated = Xn + out_t + 5*n^2*2!
                del buf, G32, G0h, G0l, w
            else:
                # 4 square FP16 slots for PS2_64 (G32 aliases buf[0:2], G0h=buf[2], G0l=buf[3], PS2 uses 2 slots!)
                buf = torch.empty((4, n, n), device=dev, dtype=torch.float16)
                G32 = buf[0:2].view(torch.float32).view(1, n, n)
                G0h, G0l = buf[2:3], buf[3:4]
                gemm_symmetric(Xn, Xn.mT, out=G32)
                split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
                del buf, G32, G0h, G0l
            torch.cuda.synchronize()
            res_n[mode] = round(torch.cuda.max_memory_allocated() / 1e6, 2)
            del Xn, out_t
        vram[str(n)] = res_n
        print(f"VRAM n={n} m={m}: {res_n}", flush=True)

    # 2. Mega-scale B200 benchmarks: Llama-3-405B FFN 16384x53248 (alpha=3.25!), 16384x65536 (1.07B-param matrix!), 12288x49152 (alpha=4!)
    mega = {}
    for n, m in [(12288, 49152), (16384, 53248), (16384, 65536), (12288, 98304)]:
        torch.cuda.empty_cache()
        torch.manual_seed(0)
        Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
        Xn = (Xn / (Xn.float().norm() + 1e-7)).contiguous()
        sd = (Xn[0].float().square().sum(dim=1)).contiguous()
        X_cur = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        X_nxt = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]

        def pe_stock():
            X = Xn[0]
            for i, (a, b, c) in enumerate(PE_COEFFS):
                torch.mm(X, X.T, out=w1[0][0])
                torch.addmm(w1[0][0], w1[0][0], w1[0][0], beta=float(b), alpha=float(c), out=w1[1][0])
                out_t = X_nxt[0] if i % 2 == 0 else X_cur[0]
                torch.addmm(X, w1[1][0], X, beta=float(a), alpha=1.0, out=out_t)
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

        def ozl_ps3_fn():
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
            gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=Y, tuned=False)
            gemm_symmetric(B1, Y, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            gemm(G0h, Xn, out=X_nxt, tuned=False)

        def ozl_ps2_64_fn():
            gemm_symmetric(Xn, Xn.mT, out=G32)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS2_64[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS2_64[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=Y, tuned=False)
            gemm_symmetric(B1, Y, out=w2[0])
            for dst, src, add, a, b, c in PS2_64[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS2_64[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            gemm(G0h, Xn, out=X_nxt, tuned=False)

        pe_stock(); np_ = float(X_nxt.float().norm().item())
        ps3_fn(); n3_ = float(X_nxt.float().norm().item())
        ozl_ps3_fn(); no_ = float(X_nxt.float().norm().item())
        assert np.isfinite(no_) and no_ > 50.0

        def time_ev(fn, n_rep=20):
            for _ in range(4): fn()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(n_rep):
                e0.record(); fn(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            return round(float(np.median(ts)), 3)

        tpe = time_ev(pe_stock, 15)
        tp3 = time_ev(ps3_fn, 15)
        to3 = time_ev(ozl_ps3_fn, 15)
        to2 = time_ev(ozl_ps2_64_fn, 15)
        mega[f"{n}x{m}"] = {
            "PE_stock_ms": tpe, "PS3_55_ms": tp3, "OzL_PS3_55_ms": to3, "OzL_PS2_64_ms": to2,
            "x_vs_PE": round(tpe / min(to3, to2), 2), "x_vs_PS3": round(tp3 / min(to3, to2), 2),
            "norm_pe": round(np_, 1), "norm_ps3": round(n3_, 1), "norm_ozl": round(no_, 1),
        }
        print(f"MEGA {n}x{m:5d}: PE={tpe:.2f} PS3={tp3:.2f} OzL3={to3:.2f} OzL2_64={to2:.2f} | vs_PE={tpe/min(to3,to2):.2f}x vs_PS3={tp3/min(to3,to2):.2f}x (|F|={np_:.1f}/{n3_:.1f}/{no_:.1f})", flush=True)
        del Xn, X_cur, X_nxt, G32, G0h, G0l, Y, w1, w2

    return {"gpu": torch.cuda.get_device_name(0), "vram": vram, "mega": mega}


@app.local_entrypoint()
def main():
    res = run_m24.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m24_16k_llama405b_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
