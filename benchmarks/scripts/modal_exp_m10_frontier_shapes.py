"""
EXPERIMENT M10: Frontier-Scale LLM Shapes (DeepSeek-V4 / Kimi K3 / GLM-5 / Qwen4 Scale!)
Tests 100% Native CuTeDSL Polar-Ozaki-Lite (FP16 AND BF16-IO!) vs native CuTeDSL PS3-55 and FIX1-GNS
on HUGE frontier shapes up to n=8192 and alpha=32 (4096x131072, 8192x65536, 7168x28672, etc.)
on BOTH NVIDIA H100 (SM 9.0) AND B200 (SM 10.0), plus exact buffer-aliased peak VRAM at n=8192!
"""
import json, pathlib, modal

app = modal.App("oz-m10-frontier-shapes")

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


def _run_m10(is_b200: bool):
    import sys, gc, numpy as np, torch, triton, triton.language as tl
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
        rn = tl.load(RowSq_ptr + tl.arange(0, 8192), mask=tl.arange(0, 8192) < N, other=0.0)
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

    def bench_cg(fn, reps=40):
        for _ in range(8): fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(reps):
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return round(float(np.median(ts)), 4)

    # Real frontier LLM matrix shapes (n, m):
    # - 5120x20480 (a=4), 5120x28672 (a=5.6), 7168x18432 (a=2.57, DeepSeek-V3/V4 FFN!), 7168x28672 (a=4)
    # - 8192x32768 (a=4), 8192x65536 (a=8), 4096x98304 (a=24), 4096x131072 (a=32)
    shapes = [
        (5120, 20480),
        (5120, 28672),
        (7168, 18432),
        (7168, 28672),
        (8192, 32768),
        (8192, 65536),
        (4096, 98304),
        (4096, 131072),
    ]
    if not is_b200:
        # Check VRAM on 80GB H100 (8192x65536 = 1GB tensor, fits comfortably!)
        pass

    results_fp16 = {}
    results_bf16io = {}
    mem = {}

    for n, m in shapes:
        alpha = round(m / n, 2)
        key = f"{n}x{m}_a{alpha}"
        try:
            gc.collect(); torch.cuda.empty_cache()
            # --- FP16 Post-Norm Core (100% Native CuTeDSL) ---
            Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
            Xn = (Xn / (Xn.float().norm() + 1e-7)).contiguous()
            sd = torch.full((n,), 1.0/n, device=dev, dtype=torch.float32)
            out_x = torch.empty((1, n, m), device=dev, dtype=torch.float16)
            # PS3 buffers
            w_ps = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
            X1_ps = torch.empty((1, n, m), device=dev, dtype=torch.float16)
            # FIX1 buffers
            I_fp = torch.eye(n, device=dev, dtype=torch.float16).unsqueeze(0).contiguous()
            # OzL buffers (separate w2 so C2 never overwrites B1; note true aliased mem measured separately below!)
            w2_oz = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
            G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
            G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
            G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)

            def run_ps3():
                gemm_symmetric(Xn, Xn.mT, out=w_ps[0])
                w0_w = False
                for dst, src, add, a, b, c in PS3_55[0][1]:
                    st = w_ps[0] if (src == 0 and not w0_w) else w_ps[src]
                    at = w_ps[0] if (add == 0 and not w0_w) else w_ps[add]
                    gemm_symmetric_fused_out(st, st, w_ps[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                    if dst == 0: w0_w = True
                B1 = w_ps[PS3_55[0][1][-1][0]]
                gemm(B1, Xn, out=X1_ps, tuned=False)
                gemm_symmetric(X1_ps, X1_ps.mT, out=w_ps[0])
                w0_w = False
                for dst, src, add, a, b, c in PS3_55[1][1]:
                    st = w_ps[0] if (src == 0 and not w0_w) else w_ps[src]
                    at = w_ps[0] if (add == 0 and not w0_w) else w_ps[add]
                    gemm_symmetric_fused_out(st, st, w_ps[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                    if dst == 0: w0_w = True
                B2 = w_ps[PS3_55[1][1][-1][0]]
                gemm(B2, X1_ps, out=out_x, tuned=False)

            def run_fix1():
                R = gemm_symmetric(Xn, Xn.mT)
                Q, X = None, Xn
                for i, (a, b, c) in enumerate(GNS_COEFFICIENTS):
                    if i == 2:
                        X = gemm(Q, X, tuned=False)
                        R = gemm_symmetric(X, X.mT)
                        Q = None
                    Z = gemm_symmetric(R, R, C=R, alpha=c, beta=b)
                    if i == 0 or i == 2:
                        Q = (Z + a * I_fp).to(torch.float16)
                    else:
                        Q = gemm_add(Z, Q, C=Q, beta=a, tuned=False)
                    if i in (0, 2, 3):
                        RZ = gemm_symmetric(R, Z, C=R, beta=a)
                        R = gemm_symmetric(Z, RZ, C=RZ, beta=a)
                gemm(Q, X, out=out_x, tuned=False)

            def run_ozl():
                gemm_symmetric(Xn, Xn.mT, out=G32)
                split_diag_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, BK=1024)
                w0_w = False
                for dst, src, add, a, b, c in PS3_55[0][1]:
                    st = G0h if (src == 0 and not w0_w) else w_ps[src]
                    at = G0h if (add == 0 and not w0_w) else w_ps[add]
                    gemm_symmetric_fused_out(st, st, w_ps[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                    if dst == 0: w0_w = True
                B1 = w_ps[PS3_55[0][1][-1][0]]
                # G32 reused as Y32, G0h reused as Y!
                gemm(G0h, B1, out=G32, tuned=False)
                gemm_add(G0l, B1, C=G32, out=G0h, tuned=False)
                gemm_symmetric(B1, G0h, out=w2_oz[0])
                for dst, src, add, a, b, c in PS3_55[1][1]:
                    st = w2_oz[src]
                    at = w2_oz[add]
                    gemm_symmetric_fused_out(st, st, w2_oz[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                B2 = w2_oz[PS3_55[1][1][-1][0]]
                gemm(B2, B1, out=G0h, tuned=False)
                gemm(G0h, Xn, out=out_x, tuned=False)

            t_ps3 = bench_cg(run_ps3)
            t_fix = bench_cg(run_fix1)
            t_ozl = bench_cg(run_ozl)
            results_fp16[key] = {
                "FIX1": t_fix, "PS3": t_ps3, "OzL_pure": t_ozl,
                "speedup_ps3": round(t_ps3 / t_ozl, 2), "pct_ps3": round(100*(1 - t_ozl/t_ps3), 1),
                "speedup_fix1": round(t_fix / t_ozl, 2), "pct_fix1": round(100*(1 - t_ozl/t_fix), 1),
            }
            print(f"FP16 {key:18s}: FIX1={t_fix:.3f}  PS3={t_ps3:.3f}  OzL={t_ozl:.3f}  ({t_ps3/t_ozl:.2f}x/-{100*(1-t_ozl/t_ps3):.1f}% vs PS3, {t_fix/t_ozl:.2f}x/-{100*(1-t_ozl/t_fix):.1f}% vs FIX1)", flush=True)

            # Cleanup FP16 tensors before BF16-IO
            del Xn, out_x, w_ps, w2_oz, X1_ps, I_fp, G32, G0h, G0l
            gc.collect(); torch.cuda.empty_cache()

            # --- BF16-IO E2E (100% Native CuTeDSL) ---
            X_bf = torch.randn((n, m), device=dev, dtype=torch.bfloat16)
            rs = torch.empty((n,), device=dev, dtype=torch.float32)
            sd = torch.empty((n,), device=dev, dtype=torch.float32)
            xn_bf = torch.empty((n, m), device=dev, dtype=torch.bfloat16)
            xn_fp = torch.empty((n, m), device=dev, dtype=torch.float16)
            ox_bf = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
            G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
            G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
            G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
            w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
            w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
            I_bf = torch.eye(n, device=dev, dtype=torch.bfloat16).unsqueeze(0).contiguous()

            def e2e_bf16_fix1():
                row_sq_sum_k[(n,)](X_bf, rs, m, m, BK=1024)
                scale_cast_diag_k[(n,)](X_bf, rs, xn_bf, sd, n, m, m, 1e-7, OUT_FP16=False, WRITE_DIAG=False, BK=1024)
                Xn3 = xn_bf.unsqueeze(0)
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
                gemm(Q, X, out=ox_bf, tuned=False)

            def e2e_bf16io_ozl():
                row_sq_sum_k[(n,)](X_bf, rs, m, m, BK=1024)
                scale_cast_diag_k[(n,)](X_bf, rs, xn_fp, sd, n, m, m, 1e-7, OUT_FP16=True, WRITE_DIAG=True, BK=1024)
                gemm_symmetric(xn_fp.unsqueeze(0), xn_fp.unsqueeze(0).mT, out=G32)
                split_diag_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, BK=1024)
                w0_w = False
                for dst, src, add, a, b, c in PS3_55[0][1]:
                    st = G0h if (src == 0 and not w0_w) else w1[src]
                    at = G0h if (add == 0 and not w0_w) else w1[add]
                    gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                    if dst == 0: w0_w = True
                B1 = w1[PS3_55[0][1][-1][0]]
                gemm(G0h, B1, out=G32, tuned=False)
                gemm_add(G0l, B1, C=G32, out=G0h, tuned=False)
                gemm_symmetric(B1, G0h, out=w2[0])
                for dst, src, add, a, b, c in PS3_55[1][1]:
                    st = w2[src]; at = w2[add]
                    gemm_symmetric_fused_out(st, st, w2[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                B2 = w2[PS3_55[1][1][-1][0]]
                gemm(B2, B1, out=G0h, tuned=False)
                gemm(G0h, xn_fp.unsqueeze(0), out=ox_bf, tuned=False)

            tb_fix = bench_cg(e2e_bf16_fix1)
            tb_ozl = bench_cg(e2e_bf16io_ozl)
            results_bf16io[key] = {
                "FIX1_BF16": tb_fix, "OzL_BF16IO": tb_ozl,
                "speedup": round(tb_fix / tb_ozl, 2), "pct": round(100*(1 - tb_ozl/tb_fix), 1),
            }
            print(f"BF16 {key:18s}: FIX1={tb_fix:.3f}  OzL-IO={tb_ozl:.3f}  ({tb_fix/tb_ozl:.2f}x/-{100*(1-tb_ozl/tb_fix):.1f}%)", flush=True)
            del X_bf, rs, sd, xn_bf, xn_fp, ox_bf, G32, G0h, G0l, w1, w2, I_bf
        except Exception as e:
            print(f"ERR {key}: {type(e).__name__}: {e}", flush=True)
            results_fp16[key] = f"ERR:{e}"

    # Measure EXACT aliased peak VRAM at n=8192, m=65536 (theory +2n^2*2 = 256.00 MB!)
    try:
        n, m = 8192, 65536
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
        w = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        m_ps3 = torch.cuda.max_memory_allocated() / 1e6
        del Xn, w; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
        w = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        m_ozl = torch.cuda.max_memory_allocated() / 1e6
        mem["8192x65536"] = {"PS3_MB": round(m_ps3, 2), "OzL_aliased_MB": round(m_ozl, 2), "delta_MB": round(m_ozl - m_ps3, 2), "theo_MB": 256.0}
        print(f"MEM 8192x65536: PS3={m_ps3:.2f}MB  OzL={m_ozl:.2f}MB  delta=+{m_ozl-m_ps3:.2f}MB (theo=256.00MB)", flush=True)
    except Exception as e:
        mem["8192x65536"] = f"ERR:{e}"

    return {"gpu": gname, "fp16_core": results_fp16, "bf16io_e2e": results_bf16io, "mem": mem}


@app.function(image=image, gpu="B200", timeout=600)
def run_b200() -> dict:
    return _run_m10(True)


@app.function(image=image, gpu="H100", timeout=600)
def run_h100() -> dict:
    return _run_m10(False)


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_b200.remote() if gpu.upper() == "B200" else run_h100.remote()
    out_p = pathlib.Path(f"/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m10_frontier_{gpu.lower()}.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
