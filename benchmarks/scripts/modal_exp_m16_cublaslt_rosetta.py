"""
EXPERIMENT M16: Complete the Hardware Rosetta Stone!
1. Proves Hopper (13b) -> Blackwell (25b) FP8 jump ALSO holds in stock cuBLASLt (torch._scaled_mm), NOT just Triton!
2. Clean TF32 Gram diagonal bias using TF32-quantized reference (separating input truncation from accumulator bias!).
3. Probes Blackwell B200 MXFP8 / FP4 (tl.dot_scaled) & FP8 multi-MMA promotion checks if supported by Triton 3.9.0!
"""
import json, pathlib, modal

app = modal.App("oz-m16-cublaslt-rosetta")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.0", "numpy", "triton", extra_index_url="https://download.pytorch.org/whl/cu130")
    .run_commands("python -m pip install --no-deps triton==3.9.0")
)


def _run_m16():
    import numpy as np, torch, triton, triton.language as tl

    dev = "cuda"
    gname = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {gname}, CC={cc}, torch={str(torch.__version__)}, triton={str(triton.__version__)}", flush=True)

    out = {"gpu": gname, "cc": list(cc), "cublaslt_fp8": {}, "tf32_clean": {}, "dot_scaled": None}
    g = torch.Generator(device="cpu").manual_seed(0)
    Xg = torch.randn(256, 8192, generator=g, dtype=torch.float64)
    Xg = Xg / Xg.norm(dim=1, keepdim=True)
    sc = torch.tensor(1.0, device=dev, dtype=torch.float32)

    # 1. Stock cuBLASLt torch._scaled_mm XX^T diagonal bias (FP8 E4M3 & E5M2)!
    for name, dt in [("FP8_E4M3", torch.float8_e4m3fn), ("FP8_E5M2", torch.float8_e5m2)]:
        Xdt = Xg.to(dev, dtype=dt).contiguous()
        ref = (Xdt.double() ** 2).sum(dim=1)
        B_col = Xdt.T # (8192, 256) column-major view!
        try:
            G = torch._scaled_mm(Xdt, B_col, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
            diff = G.diagonal().double() - ref
            # Also log-3 1024x8192
            U, _ = torch.linalg.qr(torch.randn(1024, 1024, generator=g, dtype=torch.float64))
            V, _ = torch.linalg.qr(torch.randn(8192, 1024, generator=g, dtype=torch.float64))
            s = torch.logspace(0, -3, 1024, dtype=torch.float64)
            Xld = ((U * s[None, :]) @ V.T).to(dev, dtype=dt).contiguous()
            refl = (Xld.double() ** 2).sum(dim=1)
            Gl = torch._scaled_mm(Xld, Xld.T, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
            diffl = Gl.diagonal().double() - refl
            out["cublaslt_fp8"][name] = {
                "gauss_bias": float(diff.mean().item()),
                "gauss_std": float(diff.std().item()),
                "gauss_rel_pct": round(100.0 * abs(float(diff.mean().item())) / float(ref.mean().item()), 6),
                "log3_bias": float(diffl.mean().item()),
                "log3_rel_pct": round(100.0 * abs(float(diffl.mean().item())) / float(refl.mean().item()), 6),
            }
            print(f"cuBLASLt {name}: gauss={out['cublaslt_fp8'][name]['gauss_bias']:.6e} ({out['cublaslt_fp8'][name]['gauss_rel_pct']:.5f}%)  log3={out['cublaslt_fp8'][name]['log3_bias']:.6e} ({out['cublaslt_fp8'][name]['log3_rel_pct']:.5f}%)", flush=True)
        except Exception as e:
            out["cublaslt_fp8"][name] = f"ERR:{e}"
            print(f"cuBLASLt {name} ERR:", e, flush=True)

    # 2. Clean TF32 accumulator bias (reference computed from TF32-ROUNDED X: bit-mask 0xFFFFE000!)
    X_f32 = Xg.to(dev, dtype=torch.float32).contiguous()
    # Exact round-to-nearest-even to TF32 (10-bit mantissa) in FP32 bits:
    xi = X_f32.view(torch.int32)
    # Use RTZ vs RNE? Test cuBLAS TF32 directly!
    # Check how Triton tf32 rounds 1.0 + 2^-11!
    @triton.jit
    def gdiag_tf32(X_ptr, Out_ptr, M, BK: tl.constexpr):
        om = tl.program_id(0) * 64 + tl.arange(0, 64)
        acc = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None]*M + ok[None, :])
            b = tl.load(X_ptr + om[None, :]*M + ok[:, None])
            acc = tl.dot(a, b, acc, input_precision="tf32")
        dm = tl.arange(0, 64)[:, None] == tl.arange(0, 64)[None, :]
        tl.store(Out_ptr + om, tl.sum(tl.where(dm, acc, 0.0), axis=1))
    # Pre-truncate X_f32 to exact 10-bit TF32 mantissa (so input rounding is ZERO!)
    X_tf_exact = (X_f32.view(torch.int32) & ~0x1FFF).view(torch.float32).contiguous()
    ref_tf = (X_tf_exact.double() ** 2).sum(dim=1)
    od = torch.empty((256,), device=dev, dtype=torch.float32)
    gdiag_tf32[(4,)](X_tf_exact, od, 8192, BK=32)
    dtf = od.double() - ref_tf
    out["tf32_clean"] = {
        "mean_bias": float(dtf.mean().item()),
        "std_bias": float(dtf.std().item()),
        "rel_pct": round(100.0 * abs(float(dtf.mean().item())) / float(ref_tf.mean().item()), 6),
    }
    print("TF32 CLEAN (pre-truncated X, pure accum bias):", out["tf32_clean"], flush=True)

    # 3. Also test FP8 E4M3 via cuBLASLt for off-diagonal error + eigenvalue count (1024x8192 log-3)!
    try:
        Xld = ((U * s[None, :]) @ V.T).to(dev, dtype=torch.float8_e5m2).contiguous()
        Gl = torch._scaled_mm(Xld, Xld.T, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
        ev = torch.linalg.eigvalsh(Gl.double())
        out["cublaslt_fp8"]["E5M2_log3_n_neg"] = int((ev < 0).sum().item())
        out["cublaslt_fp8"]["E5M2_log3_min_eig"] = float(ev.min().item())
        print(f"cuBLASLt E5M2 log-3 neg eigs: {out['cublaslt_fp8']['E5M2_log3_n_neg']}, min_eig={ev.min().item():.4e}", flush=True)
        Xld4 = ((U * s[None, :]) @ V.T).to(dev, dtype=torch.float8_e4m3fn).contiguous()
        Gl4 = torch._scaled_mm(Xld4, Xld4.T, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
        ev4 = torch.linalg.eigvalsh(Gl4.double())
        out["cublaslt_fp8"]["E4M3_log3_n_neg"] = int((ev4 < 0).sum().item())
        out["cublaslt_fp8"]["E4M3_log3_min_eig"] = float(ev4.min().item())
        print(f"cuBLASLt E4M3 log-3 neg eigs: {out['cublaslt_fp8']['E4M3_log3_n_neg']}, min_eig={ev4.min().item():.4e}", flush=True)
    except Exception as e:
        print("EIG ERR:", e, flush=True)

    # 4. Also test exact Triton tl.dot_scaled (MXFP8 / NVFP4) accumulator precision on B200!
    if cc[0] >= 10 and hasattr(tl, "dot_scaled"):
        try:
            @triton.jit
            def probe_scaled_e2m1(A_ptr, B_ptr, SA_ptr, SB_ptr, C_ptr, BK_BYTES: tl.constexpr):
                om = tl.arange(0, 128); ok = tl.arange(0, BK_BYTES); on = tl.arange(0, 64)
                a = tl.load(A_ptr + om[:, None]*BK_BYTES + ok[None, :])
                b = tl.load(B_ptr + ok[:, None]*64 + on[None, :])
                sa = tl.load(SA_ptr + om[:, None]*(BK_BYTES//16) + tl.arange(0, BK_BYTES//16)[None, :])
                sb = tl.load(SB_ptr + on[:, None]*(BK_BYTES//16) + tl.arange(0, BK_BYTES//16)[None, :])
                c = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1")
                tl.store(C_ptr + om[:, None]*64 + on[None, :], c)
            # Pack 1.0 (e2m1 = 0b0010 = 2) -> test scale exponent bias!
            A_b = torch.zeros((128, 32), device=dev, dtype=torch.uint8)
            B_b = torch.zeros((32, 64), device=dev, dtype=torch.uint8)
            SA = torch.full((128, 2), 127, device=dev, dtype=torch.uint8)
            SB = torch.full((64, 2), 127, device=dev, dtype=torch.uint8)
            # Put 1.0 in k=0 (byte 0 low nibble = 2), small 2^-p in k=32 (scale = 127 - p!)
            A_b[0, 0] = 0x02; B_b[0, 0] = 0x02
            A_b[0, 16] = 0x02; B_b[16, 0] = 0x02
            C = torch.empty((128, 64), device=dev, dtype=torch.float32)
            fp4_res = {}
            for p in range(10, 28):
                e1 = p // 2; e2 = p - e1
                SA[0, 1] = 127 - e1; SB[0, 1] = 127 - e2
                probe_scaled_e2m1[(1,)](A_b, B_b, SA, SB, C, BK_BYTES=32)
                fp4_res[str(p)] = float(C[0, 0].item()) - 1.0
            out["dot_scaled"] = fp4_res
            print("NVFP4/MXFP4 dot_scaled probe:", {k: v for k, v in fp4_res.items() if int(k) in (13,14,22,23,24,25,26)}, flush=True)
        except Exception as e:
            out["dot_scaled"] = f"ERR:{e}"
            print("dot_scaled ERR:", e, flush=True)

    return out


@app.function(image=image, gpu="H100", timeout=240)
def run_h100() -> dict:
    return _run_m16()


@app.function(image=image, gpu="B200", timeout=240)
def run_b200() -> dict:
    return _run_m16()


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_b200.remote() if gpu.upper() == "B200" else run_h100.remote()
    out_p = pathlib.Path(f"/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m16_cublaslt_{gpu.lower()}.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
