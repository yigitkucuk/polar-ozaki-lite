"""
EXPERIMENT M3: Push Lines 2 & 4 Faster on B200 (Inspect CuTeDSL quack options + Triton tile/stage sweep + quack.gemm_add 2-call)!
Checks whether Y = (G0_h + G0_l) @ B1 can run even FASTER via:
  (a) Tuned Triton oz2_mm_k (larger tiles, BK=32/64, num_stages=2..5, num_warps=4/8, GM=4/8)
  (b) Two-call native CuTeDSL quack.gemm(G0_h, B1) + quack.gemm_add(G0_l, B1, Y) (wait: check FP32 accum!)
  (c) cuBLAS torch.addmm(G0_h@B1, G0_l, B1) vs fused Triton
  (d) Tuned gram_split_k vs quack.gemm_symmetric(out=fp32) + tiny split kernel!
And checks exact CuTeDSL gemm_symmetric_fused capabilities (BF16/FP32 epilogue).
"""
import json, pathlib, modal

app = modal.App("oz-m3-tune-b200")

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


@app.function(image=image, gpu="B200", timeout=900)
def run_m3() -> dict:
    import inspect, sys, numpy as np, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    import polar_switch.gemm_symmetric_fused as gsf_mod
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print("GPU:", torch.cuda.get_device_name(0), "torch=", torch.__version__, "triton=", triton.__version__, flush=True)
    print("gemm_symmetric sig:", inspect.signature(gemm_symmetric))
    print("gemm_add sig:", inspect.signature(gemm_add))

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

    # Split-stack alternative: Y = fp16(Ah @ B + Al @ B) via single-dot loop over 2*N (loads B once per k-pair? no, standard 2-pass)
    @triton.jit
    def oz2_cat_k(Ah_ptr, Al_ptr, B_ptr, Out_ptr, N, sm, sk,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
        # First pass Ah @ B, second pass Al @ B (better L2/register reuse on B? measure!)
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
            b  = tl.load(B_ptr  + ok[:, None]*sm + on[None, :]*sk)
            acc = tl.dot(ah, b, acc)
        for k in range(0, N, BK):
            ok = k + tl.arange(0, BK)
            al = tl.load(Al_ptr + om[:, None]*sm + ok[None, :]*sk)
            b  = tl.load(B_ptr  + ok[:, None]*sm + on[None, :]*sk)
            acc = tl.dot(al, b, acc)
        tl.store(Out_ptr + om[:, None]*sm + on[None, :]*sk, acc.to(tl.float16))

    # Line 2: split FP32 G0 -> (G0h, G0l) + optional diag overwrite
    @triton.jit
    def split_diag_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, BK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BK + tl.arange(0, BK)
        mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N
        col = idx % N
        d = tl.load(Diag_ptr + row, mask=mk, other=0.0)
        v = tl.where(row == col, d, v)
        vh = v.to(tl.float16)
        vl = (v - vh.to(tl.float32)).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk)
        tl.store(Ol_ptr + idx, vl, mask=mk)

    @triton.jit
    def tri_coord(pid):
        m_est = tl.math.floor((tl.math.sqrt(8.0 * pid.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
        tri = m_est * (m_est + 1) // 2
        if tri > pid: m_est -= 1; tri = m_est * (m_est + 1) // 2
        elif (m_est + 1) * (m_est + 2) // 2 <= pid: m_est += 1; tri = m_est * (m_est + 1) // 2
        return m_est, pid - tri

    @triton.jit
    def gram_split_k(X_ptr, Diag_ptr, Outh_ptr, Outl_ptr, N, K, sxm, sxk, som, sok,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm, pn = tri_coord(tl.program_id(0))
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None]*sxm + ok[None, :]*sxk)
            b = tl.load(X_ptr + on[None, :]*sxm + ok[:, None]*sxk)
            acc = tl.dot(a, b, acc)
        if pm == pn:
            d_vec = tl.load(Diag_ptr + om)
            acc = tl.where(om[:, None] == on[None, :], d_vec[:, None], acc)
        oh = acc.to(tl.float16)
        ol = (acc - oh.to(tl.float32)).to(tl.float16)
        tl.store(Outh_ptr + om[:, None]*som + on[None, :]*sok, oh)
        tl.store(Outl_ptr + om[:, None]*som + on[None, :]*sok, ol)
        if pm != pn:
            tl.store(Outh_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(oh))
            tl.store(Outl_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(ol))

    def time_cg(fn, reps=60):
        for _ in range(10): fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(reps):
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return round(float(np.median(ts)), 4)

    res = {"gpu": torch.cuda.get_device_name(0), "line4_y": {}, "line2_g0": {}, "quack_gemm_sym_sig": str(inspect.signature(gemm_symmetric))}

    # Sweep line 4 (Y = Ah@B + Al@B) for n in {1024, 2048, 4096}
    cfgs_y = [
        (128, 128, 64, 8, 8, 3),
        (128, 256, 64, 8, 8, 3),
        (256, 128, 64, 8, 8, 3),
        (128, 256, 64, 4, 8, 4),
        (128, 128, 64, 4, 4, 4),
        (128, 128, 32, 4, 4, 4),
        (128, 128, 64, 8, 8, 4),
    ]
    for n in (1024, 2048, 4096):
        Ah = torch.randn((n, n), device=dev, dtype=torch.float16) * 0.01
        Al = torch.randn((n, n), device=dev, dtype=torch.float16) * 1e-5
        B = torch.randn((n, n), device=dev, dtype=torch.float16) * 0.1
        Y = torch.empty((n, n), device=dev, dtype=torch.float16)
        Y32 = torch.empty((n, n), device=dev, dtype=torch.float32)
        d = {}
        # Reference exact FP32
        ref = (Ah.float() @ B.float() + Al.float() @ B.float()).to(torch.float16)
        for BM, BN, BK, GM, nw, ns in cfgs_y:
            key = f"oz2_{BM}x{BN}x{BK}_w{nw}s{ns}"
            try:
                grid = (triton.cdiv(n, BM) * triton.cdiv(n, BN),)
                oz2_mm_k[grid](Ah, Al, B, Y, n, n, 1, BM=BM, BN=BN, BK=BK, GM=GM, num_warps=nw, num_stages=ns)
                d[key] = time_cg(lambda: oz2_mm_k[grid](Ah, Al, B, Y, n, n, 1, BM=BM, BN=BN, BK=BK, GM=GM, num_warps=nw, num_stages=ns))
            except Exception as e:
                d[key] = f"ERR:{e}"
        for BM, BN, BK, GM, nw, ns in [(128, 256, 64, 8, 8, 3), (128, 128, 64, 8, 8, 3)]:
            key = f"cat_{BM}x{BN}x{BK}_w{nw}s{ns}"
            try:
                grid = (triton.cdiv(n, BM) * triton.cdiv(n, BN),)
                d[key] = time_cg(lambda: oz2_cat_k[grid](Ah, Al, B, Y, n, n, 1, BM=BM, BN=BN, BK=BK, GM=GM, num_warps=nw, num_stages=ns))
            except Exception as e:
                d[key] = f"ERR:{e}"
        # CuTeDSL two-call quack.gemm + quack.gemm_add (exact FP32 intermediate Y32!)
        try:
            def two_quack():
                gemm(Ah.unsqueeze(0), B.unsqueeze(0), out=Y32.unsqueeze(0), tuned=False)
                gemm_add(Al.unsqueeze(0), B.unsqueeze(0), C=Y32.unsqueeze(0), out=Y.unsqueeze(0), tuned=False)
            two_quack()
            err = float((Y.float() - ref.float()).abs().max().item())
            d["quack_2call_fp32"] = {"ms": time_cg(two_quack), "max_err": err}
        except Exception as e:
            d["quack_2call_fp32"] = f"ERR:{e}"
        # cuBLAS 2-call FP32 accum -> FP16 cast
        try:
            def two_cublas():
                torch.mm(Ah, B, out=Y32) # wait: torch.mm FP16->FP32 not supported; test addmm FP16->FP16!
                torch.addmm(Y32, Al, B, out=Y32)
                Y.copy_(Y32)
            two_cublas()
            d["cublas_2call_fp32"] = time_cg(two_cublas)
        except Exception as e:
            d["cublas_2call_fp32"] = f"NA:{type(e).__name__}"
        # cuBLAS FP16-accum addmm
        try:
            def two_cublas_f16():
                torch.mm(Ah, B, out=Y)
                torch.addmm(Y, Al, B, out=Y)
            two_cublas_f16()
            err = float((Y.float() - ref.float()).abs().max().item())
            d["cublas_2call_f16"] = {"ms": time_cg(two_cublas_f16), "max_err": err}
        except Exception as e:
            d["cublas_2call_f16"] = f"ERR:{e}"
        # Single native CuTeDSL gemm (1-limb baseline floor = theoretical max!)
        d["floor_1limb_quack"] = time_cg(lambda: gemm(Ah.unsqueeze(0), B.unsqueeze(0), out=Y.unsqueeze(0), tuned=False))
        d["floor_1limb_cublas"] = time_cg(lambda: torch.mm(Ah, B, out=Y))
        res["line4_y"][str(n)] = d
        print(f"LINE4 n={n}:", json.dumps(d), flush=True)

    # Sweep line 2 (G0 split) for (2048,8192), (4096,16384), (4096,65536)
    for n, m in [(2048, 8192), (4096, 16384), (4096, 65536)]:
        X = torch.randn((n, m), device=dev, dtype=torch.float16) * 0.01
        Oh = torch.empty((n, n), device=dev, dtype=torch.float16)
        Ol = torch.empty((n, n), device=dev, dtype=torch.float16)
        G32 = torch.empty((n, n), device=dev, dtype=torch.float32)
        diag = (X.float().pow(2).sum(dim=1)).contiguous()
        d = {}
        for BM, BN, BK, nw, ns in [(128, 128, 64, 8, 3), (128, 256, 64, 8, 3), (256, 128, 64, 8, 3), (128, 256, 64, 8, 4)]:
            key = f"triton_{BM}x{BN}x{BK}_w{nw}s{ns}"
            try:
                nt_m, nt_n = n // BM, n // BN
                if BM == BN:
                    grid = (nt_m * (nt_m + 1) // 2,)
                    d[key] = time_cg(lambda: gram_split_k[grid](X, diag, Oh, Ol, n, m, m, 1, n, 1, BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=ns))
            except Exception as e:
                d[key] = f"ERR:{e}"
        try:
            def qk_fp32_split():
                gemm_symmetric(X.unsqueeze(0), X.unsqueeze(0).mT, out=G32.unsqueeze(0))
                split_diag_k[(triton.cdiv(n*n, 1024),)](G32, diag, Oh, Ol, n*n, n, BK=1024)
            qk_fp32_split()
            d["quack_fp32_plus_split"] = time_cg(qk_fp32_split)
        except Exception as e:
            d["quack_fp32_plus_split"] = f"ERR:{e}"
        d["floor_quack_fp16"] = time_cg(lambda: gemm_symmetric(X.unsqueeze(0), X.unsqueeze(0).mT, out=Oh.unsqueeze(0)))
        res["line2_g0"][f"{n}x{m}"] = d
        print(f"LINE2 {n}x{m}:", json.dumps(d), flush=True)

    return res


@app.local_entrypoint()
def main():
    res = run_m3.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m3_tune_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
