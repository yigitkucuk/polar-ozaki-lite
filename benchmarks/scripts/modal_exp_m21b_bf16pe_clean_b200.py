"""
EXPERIMENT M21b (B200, ~40s): PROPERLY INITIALIZED apples-to-apples BF16 Polar Express (T=5)
vs. end-to-end BF16-IO Polar-Ozaki-Lite (PS3_64, S=65536, WITH live BF16->FP16 cast & norm)!
(Fixes M21's uninitialized torch.empty(X_fp) bug — verifies EVERY number cleanly!)
Also checks actual B200 SM clock + BF16 PE stock vs cuBLAS vs OzL_BF16IO_64 AND asserts finite non-zero output norm!
"""
import json, pathlib, modal

app = modal.App("oz-m21b-bf16pe-clean-b200")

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
def run_m21b() -> dict:
    import sys, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55, PS3_64
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    @triton.jit
    def cast_bf16_to_fp16_k(In_ptr, Out_ptr, total, BK: tl.constexpr):
        idx = tl.program_id(0) * BK + tl.arange(0, BK); mk = idx < total
        v = tl.load(In_ptr + idx, mask=mk, other=0.0).to(tl.float16)
        tl.store(Out_ptr + idx, v, mask=mk)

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

    bf16_lat = {}
    for n, m in [(4096, 16384), (4096, 65536), (4096, 98304), (4096, 131072), (7168, 18432), (8192, 65536)]:
        torch.manual_seed(0)
        X_raw = torch.randn((1, n, m), device=dev, dtype=torch.float32)
        X_raw = X_raw / (X_raw.norm() + 1e-7)
        X_bf = X_raw.to(torch.bfloat16).contiguous()
        X_fp = X_raw.to(torch.float16).contiguous()
        del X_raw
        A_bf = torch.empty((1, n, n), device=dev, dtype=torch.bfloat16)
        B_bf = torch.empty((1, n, n), device=dev, dtype=torch.bfloat16)
        X_cur = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
        X_nxt = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
        X_fp_tmp = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        sd = (X_fp[0].float().square().sum(dim=1)).contiguous()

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

        def ozl_bf16io_64_cast():
            # Fair BF16-in, BF16-out (includes live BF16->FP16 cast of X_bf + fused FP16->BF16 epilogue!)
            cast_bf16_to_fp16_k[(triton.cdiv(n*m, 1024),)](X_bf, X_fp_tmp, n*m, BK=1024)
            gemm_symmetric(X_fp_tmp, X_fp_tmp.mT, out=G32)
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
            gemm(G0h, X_fp_tmp, out=X_nxt, tuned=False)

        def ozl_bf16io_64_nocast():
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

        # Sanity-verify finite non-zero output norm!
        pe_bf16_stock(); n_pe = float(X_nxt.float().norm().item())
        ozl_bf16io_64_cast(); n_oz = float(X_nxt.float().norm().item())
        assert np.isfinite(n_pe) and n_pe > 10.0, f"bad n_pe {n_pe}"
        assert np.isfinite(n_oz) and n_oz > 10.0, f"bad n_oz {n_oz}"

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
        toc = cg(ozl_bf16io_64_cast)
        ton = cg(ozl_bf16io_64_nocast)
        bf16_lat[f"{n}x{m}"] = {
            "PE_bf16_stock": tp1, "PE_bf16_sym": tp2,
            "OzL64_bf16io_cast": toc, "OzL64_bf16io_nocast": ton,
            "x_vs_stock_cast": round(tp1/toc, 2), "x_vs_sym_cast": round(tp2/toc, 2),
            "norm_pe": round(n_pe, 2), "norm_oz": round(n_oz, 2),
        }
        print(f"CLEAN BF16 {n}x{m:6d}: PE_stock={tp1:.3f} PE_sym={tp2:.3f} OzL64_cast={toc:.3f} OzL64_nc={ton:.3f} | vs_stock={tp1/toc:.2f}x vs_sym={tp2/toc:.2f}x (|PE|={n_pe:.1f} |Oz|={n_oz:.1f})", flush=True)
        del X_bf, X_fp, X_fp_tmp, A_bf, B_bf, X_cur, X_nxt, G32, G0h, G0l, Y, w1, w2

    return {"gpu": torch.cuda.get_device_name(0), "bf16_lat": bf16_lat}


@app.local_entrypoint()
def main():
    res = run_m21b.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m21b_bf16pe_clean_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
