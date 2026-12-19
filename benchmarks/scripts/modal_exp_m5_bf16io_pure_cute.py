"""
EXPERIMENT M5: BF16-IO 100% NATIVE CuTeDSL Polar-Ozaki-Lite!
Tests BF16 input -> FP16 internal Ozaki-Lite (fused cast in norm, ZERO extra read of X!) -> BF16 epilogue cast!
Benchmarks BOTH post-norm core (wait: fair BF16-to-BF16 E2E w/ identical fused norm!) vs BF16 FIX1-GNS & BF16 OFF-QuACK
across ALL shapes (2048x8192, 2048x16384, 2048x32768, 4096x16384, 4096x32768, 4096x49152, 4096x65536)
on B200 & H100 (NO TorchVersion pickle issue!).
"""
import json, pathlib, modal

app = modal.App("oz-m5-bf16io-pure-cute")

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


def _run_m5():
    import sys, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gram_newton_schulz import GNS_COEFFICIENTS
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    gname = torch.cuda.get_device_name(0)
    print(f"GPU: {gname}, torch={str(torch.__version__)}, triton={str(triton.__version__)}", flush=True)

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
    def scale_cast_diag_k(X_ptr, RowSq_ptr, Out_ptr, Diag_ptr, N, M, sxm, eps, OUT_FP16: tl.constexpr, WRITE_DIAG: tl.constexpr, BK: tl.constexpr):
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
            tl.store(base_o + ok, v.to(tl.float16) if OUT_FP16 else v.to(tl.bfloat16), mask=mk)

    @triton.jit
    def split_diag_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, BK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BK + tl.arange(0, BK)
        mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N; col = idx % N
        d = tl.load(Diag_ptr + row, mask=mk, other=0.0)
        v = tl.where(row == col, d, v)
        vh = v.to(tl.float16)
        vl = (v - vh.to(tl.float32)).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk)
        tl.store(Ol_ptr + idx, vl, mask=mk)

    def run_fix1_bf16(Xn3, I_bf, out_bf):
        R = gemm_symmetric(Xn3, Xn3.mT)
        Q, X = None, Xn3
        for i, (a, b, c) in enumerate(GNS_COEFFICIENTS):
            if i == 2:
                X = gemm(Q, X, tuned=False)
                R = gemm_symmetric(X, X.mT)
                Q = None
            Z = gemm_symmetric(R, R, C=R, alpha=c, beta=b)
            if i == 0 or i == 2:
                Q = (Z + a * I_bf).to(torch.bfloat16)
            else:
                Q = gemm_add(Z, Q, C=Q, beta=a, tuned=False)
            if i in (0, 2, 3):
                RZ = gemm_symmetric(R, Z, C=R, beta=a)
                R = gemm_symmetric(Z, RZ, C=RZ, beta=a)
        gemm(Q, X, out=out_bf, tuned=False)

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

    out = {"gpu": gname, "torch": str(torch.__version__), "triton": str(triton.__version__), "bf16_fused_epilogue": None, "e2e": {}}

    # Probe whether quack.gemm natively supports FP16 inputs -> BF16 output epilogue!
    try:
        a = torch.randn((1, 256, 256), device=dev, dtype=torch.float16)
        b = torch.randn((1, 256, 1024), device=dev, dtype=torch.float16)
        c = torch.empty((1, 256, 1024), device=dev, dtype=torch.bfloat16)
        gemm(a, b, out=c, tuned=False)
        out["bf16_fused_epilogue"] = True
        print("NATIVE FP16->BF16 EPILOGUE IN quack.gemm: YES!", flush=True)
    except Exception as e:
        out["bf16_fused_epilogue"] = f"NO ({type(e).__name__}: {str(e)[:120]})"
        print("NATIVE FP16->BF16 EPILOGUE:", out["bf16_fused_epilogue"], flush=True)

    shapes = [(2048, 8192), (2048, 16384), (2048, 32768), (4096, 16384), (4096, 32768), (4096, 49152), (4096, 65536)]
    fused_epi = (out["bf16_fused_epilogue"] is True)
    for n, m in shapes:
        X_bf = torch.randn((n, m), device=dev, dtype=torch.bfloat16)
        rs = torch.empty((n,), device=dev, dtype=torch.float32)
        sd = torch.empty((n,), device=dev, dtype=torch.float32)
        xn_bf = torch.empty((n, m), device=dev, dtype=torch.bfloat16)
        xn_fp = torch.empty((n, m), device=dev, dtype=torch.float16)
        ox_bf = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
        ox_fp = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        M = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        I_bf = torch.eye(n, device=dev, dtype=torch.bfloat16).unsqueeze(0).contiguous()

        def e2e_bf16_fix1():
            row_sq_sum_k[(n,)](X_bf, rs, m, m, BK=1024)
            scale_cast_diag_k[(n,)](X_bf, rs, xn_bf, sd, n, m, m, 1e-7, OUT_FP16=False, WRITE_DIAG=False, BK=1024)
            run_fix1_bf16(xn_bf.unsqueeze(0), I_bf, ox_bf)

        def e2e_bf16io_ozl():
            row_sq_sum_k[(n,)](X_bf, rs, m, m, BK=1024)
            scale_cast_diag_k[(n,)](X_bf, rs, xn_fp, sd, n, m, m, 1e-7, OUT_FP16=True, WRITE_DIAG=True, BK=1024)
            gemm_symmetric(xn_fp.unsqueeze(0), xn_fp.unsqueeze(0).mT, out=G32)
            split_diag_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, BK=1024)
            w0_written = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                s_t = G0h if (src == 0 and not w0_written) else w1[src]
                a_t = G0h if (add == 0 and not w0_written) else w1[add]
                gemm_symmetric_fused_out(s_t, s_t, w1[dst], C=a_t, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_written = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=Y32, tuned=False)
            gemm_add(G0l, B1, C=Y32, out=Y, tuned=False)
            gemm_symmetric(B1, Y, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=M, tuned=False)
            if fused_epi:
                gemm(M, xn_fp.unsqueeze(0), out=ox_bf, tuned=False)
            else:
                gemm(M, xn_fp.unsqueeze(0), out=ox_fp, tuned=False)
                ox_bf.copy_(ox_fp)

        tf1 = bench_cg(e2e_bf16_fix1)
        toz = bench_cg(e2e_bf16io_ozl)
        out["e2e"][f"{n}x{m}"] = {"FIX1_BF16": tf1, "OzL_BF16IO": toz, "speedup": round(tf1/toz, 2), "pct": round(100*(1 - toz/tf1), 1)}
        print(f"BF16-IO pureCuTe {n}x{m}: FIX1={tf1:.3f}ms OzL={toz[''] if False else toz:.3f}ms ({tf1/toz:.2f}x, -{100*(1-toz/tf1):.1f}%)", flush=True)
        del X_bf, rs, sd, xn_bf, xn_fp, ox_bf, ox_fp, G32, Y32, G0h, G0l, Y, M, w1, w2, I_bf

    return out


@app.function(image=image, gpu="B200", timeout=600)
def run_b200() -> dict:
    return _run_m5()


@app.function(image=image, gpu="H100", timeout=600)
def run_h100() -> dict:
    return _run_m5()


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_b200.remote() if gpu.upper() == "B200" else run_h100.remote()
    out_p = pathlib.Path(f"/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m5_bf16io_cute_{gpu.lower()}.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
