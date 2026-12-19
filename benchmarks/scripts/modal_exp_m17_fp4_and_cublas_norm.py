"""
EXPERIMENT M17: Tighten two loose ends from M16!
1. Normal-range (scale=64 so entries aren't E4M3 subnormals!) cuBLASLt FP8_E4M3 XX^T diagonal bias + off-diag check on H100 vs B200,
   PLUS raw Triton wgmma with K=8192 AND explicit CUDA-core promotion every 128 K-elements (proving WHY cuBLASLt gets 0.0%!).
2. True multi-term bit-width probe (1.0 + 31*2^-p, catching 24/25/26-bit internal precision!) for Blackwell B200
   tl.dot_scaled e2m1 (MXFP4/NVFP4) and e4m3fn (MXFP8) so we don't confuse FP32 output rounding with internal accumulator width!
"""
import json, pathlib, modal

app = modal.App("oz-m17-fp4-cublas-norm")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.0", "numpy", "triton", extra_index_url="https://download.pytorch.org/whl/cu130")
    .run_commands("python -m pip install --no-deps triton==3.9.0")
)


def _run_m17():
    import torch, triton, triton.language as tl

    dev = "cuda"
    cc = torch.cuda.get_device_capability(0)
    out = {"gpu": torch.cuda.get_device_name(0), "cc": list(cc)}

    # 1. Normal-range E4M3 test: row-norm ~1, scale X by 16 so entries ~ 0.17 (normal E4M3, not subnormal!)
    g = torch.Generator(device="cpu").manual_seed(0)
    Xg = torch.randn(256, 8192, generator=g, dtype=torch.float64)
    Xg = (Xg / Xg.norm(dim=1, keepdim=True)) * 16.0
    Xdt = Xg.to(dev, dtype=torch.float8_e4m3fn).contiguous()
    ref = (Xdt.double() ** 2).sum(dim=1)
    sc = torch.tensor(1.0, device=dev, dtype=torch.float32)

    # cuBLASLt on normal-range E4M3
    G_cb = torch._scaled_mm(Xdt, Xdt.T, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
    dcb = G_cb.diagonal().double() - ref
    out["cublaslt_e4m3_norm16"] = {
        "diag_mean": float(ref.mean().item()),
        "mean_bias": float(dcb.mean().item()),
        "std_bias": float(dcb.std().item()),
        "max_abs": float(dcb.abs().max().item()),
        "rel_pct": round(100.0 * abs(float(dcb.mean().item())) / float(ref.mean().item()), 6),
    }

    # Test with non-trivial scales (randn * 100) + K=8192, AND raw Triton wgmma WITHOUT vs WITH CUDA-core promotion!
    # Also test exact 1.0 + 127*2^-14 in cuBLASLt E4M3 (K=8192)!
    A_p = torch.zeros((256, 8192), device=dev, dtype=torch.float32)
    B_p = torch.zeros((8192, 256), device=dev, dtype=torch.float32)
    A_p[0, 0] = 1.0; B_p[0, 0] = 1.0
    A_p[0, 1:] = 2.0 ** (-7); B_p[1:, 0] = 2.0 ** (-7) # exact E4M3 normals! product = 2^-14!
    A8 = A_p.to(torch.float8_e4m3fn).contiguous()
    B8 = B_p.to(torch.float8_e4m3fn).T.contiguous().T  # col-major
    G_p = torch._scaled_mm(A8, B8, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
    exact_p14 = 1.0 + 8191.0 * (2.0 ** (-14))
    out["cublaslt_p14_k8192"] = {
        "got": float(G_p[0, 0].item()),
        "exact": exact_p14,
        "ratio": round((float(G_p[0, 0].item()) - 1.0) / (8191.0 * 2.0 ** (-14)), 6),
    }

    # Raw Triton wgmma / tcgen05 (no promotion) vs periodic promotion every BK=128 on the EXACT same A8, B8 & Xdt!
    @triton.jit
    def gdiag_raw_k(X_ptr, Out_ptr, M, BK: tl.constexpr):
        om = tl.program_id(0) * 64 + tl.arange(0, 64)
        acc = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None] * M + ok[None, :])
            b = tl.load(X_ptr + om[None, :] * M + ok[:, None])
            acc = tl.dot(a, b, acc)
        dm = tl.arange(0, 64)[:, None] == tl.arange(0, 64)[None, :]
        tl.store(Out_ptr + om, tl.sum(tl.where(dm, acc, 0.0), axis=1))

    @triton.jit
    def gdiag_promo_k(X_ptr, Out_ptr, M, BK: tl.constexpr):
        om = tl.program_id(0) * 64 + tl.arange(0, 64)
        outer = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None] * M + ok[None, :])
            b = tl.load(X_ptr + om[None, :] * M + ok[:, None])
            outer += tl.dot(a, b) # fresh 0-initialized dot promoted to CUDA-core FP32 every BK!
        dm = tl.arange(0, 64)[:, None] == tl.arange(0, 64)[None, :]
        tl.store(Out_ptr + om, tl.sum(tl.where(dm, outer, 0.0), axis=1))

    for bk in (32, 128):
        od_r = torch.empty((256,), device=dev, dtype=torch.float32)
        od_p = torch.empty((256,), device=dev, dtype=torch.float32)
        gdiag_raw_k[(4,)](Xdt, od_r, 8192, BK=bk)
        gdiag_promo_k[(4,)](Xdt, od_p, 8192, BK=bk)
        dr = od_r.double() - ref
        dp = od_p.double() - ref
        out[f"triton_norm16_bk{bk}_raw"] = {
            "mean_bias": float(dr.mean().item()),
            "rel_pct": round(100.0 * abs(float(dr.mean().item())) / float(ref.mean().item()), 6),
        }
        out[f"triton_norm16_bk{bk}_promo"] = {
            "mean_bias": float(dp.mean().item()),
            "rel_pct": round(100.0 * abs(float(dp.mean().item())) / float(ref.mean().item()), 6),
        }

    # Test single-K=128 raw Triton dot on exact p=14 (1 + 8191*2^-14) too, matching cuBLASLt!
    @triton.jit
    def dot_p14_raw_k(A_ptr, B_ptr, C_ptr, M, BK: tl.constexpr):
        om = tl.arange(0, 64); on = tl.arange(0, 64)
        acc = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(A_ptr + om[:, None] * M + ok[None, :])
            b = tl.load(B_ptr + ok[:, None] * 64 + on[None, :])
            acc = tl.dot(a, b, acc)
        tl.store(C_ptr + om[:, None] * 64 + on[None, :], acc)

    @triton.jit
    def dot_p14_promo_k(A_ptr, B_ptr, C_ptr, M, BK: tl.constexpr):
        om = tl.arange(0, 64); on = tl.arange(0, 64)
        outer = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(A_ptr + om[:, None] * M + ok[None, :])
            b = tl.load(B_ptr + ok[:, None] * 64 + on[None, :])
            outer += tl.dot(a, b)
        tl.store(C_ptr + om[:, None] * 64 + on[None, :], outer)

    A64 = A_p[:64].to(torch.float8_e4m3fn).contiguous()
    B64 = B_p[:, :64].to(torch.float8_e4m3fn).contiguous()
    C64 = torch.empty((64, 64), device=dev, dtype=torch.float32)
    dot_p14_raw_k[(1,)](A64, B64, C64, 8192, BK=128)
    raw_r = (float(C64[0, 0].item()) - 1.0) / (8191.0 * 2.0 ** (-14))
    dot_p14_promo_k[(1,)](A64, B64, C64, 8192, BK=128)
    pro_r = (float(C64[0, 0].item()) - 1.0) / (8191.0 * 2.0 ** (-14))
    out["p14_k8192_bk128"] = {"triton_raw_ratio": round(raw_r, 6), "triton_promo_ratio": round(pro_r, 6)}

    # Also test cuBLASLt with p=14 INSIDE a single K=128 chunk? No, test p=14 for BK=128 (already K=8192 shows ratio!)
    # Check cuBLASLt E4M3 with p=14 on 1+127*2^-14 and 1+31*2^-14!
    for K_s in (32, 128, 256):
        Ap = torch.zeros((256, K_s), device=dev, dtype=torch.float32)
        Bp = torch.zeros((K_s, 256), device=dev, dtype=torch.float32)
        Ap[0, 0] = 1.0; Bp[0, 0] = 1.0
        Ap[0, 1:] = 2.0 ** (-7); Bp[1:, 0] = 2.0 ** (-7)
        Gp = torch._scaled_mm(Ap.to(torch.float8_e4m3fn).contiguous(),
                              Bp.to(torch.float8_e4m3fn).T.contiguous().T,
                              scale_a=sc, scale_b=sc, out_dtype=torch.float32)
        out[f"cublaslt_p14_k{K_s}"] = round((float(Gp[0, 0].item()) - 1.0) / ((K_s - 1) * 2.0 ** (-14)), 6)

    # 2. Blackwell B200 multi-term bit-width probe for tl.dot_scaled (e2m1 / MXFP4 & e4m3fn / MXFP8)!
    if cc[0] >= 10 and hasattr(tl, "dot_scaled"):
        @triton.jit
        def probe_scaled_e2m1_sum(A_ptr, B_ptr, SA_ptr, SB_ptr, C_ptr, BK_BYTES: tl.constexpr):
            om = tl.arange(0, 128); ok = tl.arange(0, BK_BYTES); on = tl.arange(0, 64)
            a = tl.load(A_ptr + om[:, None]*BK_BYTES + ok[None, :])
            b = tl.load(B_ptr + ok[:, None]*64 + on[None, :])
            sa = tl.load(SA_ptr + om[:, None]*(BK_BYTES//16) + tl.arange(0, BK_BYTES//16)[None, :])
            sb = tl.load(SB_ptr + on[:, None]*(BK_BYTES//16) + tl.arange(0, BK_BYTES//16)[None, :])
            c = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1")
            tl.store(C_ptr + om[:, None]*64 + on[None, :], c)

        # BK_BYTES = 16 * 16 = 256 bytes -> K = 512 elements -> 16 scale blocks of 32!
        # Block 0 (k=0): 1.0*1.0 = 1.0; Blocks 1..15 (15 blocks * 32 elems = 480 terms of 2^-p)!
        BK_B = 256
        NB = BK_B // 16  # 16 blocks
        A_b = torch.zeros((128, BK_B), device=dev, dtype=torch.uint8)
        B_b = torch.zeros((BK_B, 64), device=dev, dtype=torch.uint8)
        SA = torch.full((128, NB), 127, device=dev, dtype=torch.uint8)
        SB = torch.full((64, NB), 127, device=dev, dtype=torch.uint8)
        A_b[0, 0] = 0x02; B_b[0, 0] = 0x02  # 1.0 * 1.0
        for blk in range(1, NB):
            for j in range(16):
                # pack two 1.0 (0x22) into every byte of blocks 1..15!
                A_b[0, blk*16 + j] = 0x22
                B_b[blk*16 + j, 0] = 0x22
        C = torch.empty((128, 64), device=dev, dtype=torch.float32)
        e2m1_sum = {}
        n_small = (NB - 1) * 32  # 480 terms!
        for p in range(20, 29):
            e1 = p // 2; e2 = p - e1
            SA[0, 1:] = 127 - e1
            SB[0, 1:] = 127 - e2
            kern = probe_scaled_e2m1_sum[(1,)](A_b, B_b, SA, SB, C, BK_BYTES=BK_B)
            got = float(C[0, 0].item()) - 1.0
            exact = n_small * (2.0 ** (-p))
            e2m1_sum[str(p)] = {"got": got, "exact": exact, "ratio": round(got / exact, 4)}
        ptx_s = []
        try:
            for ln in kern.asm.get("ptx", "").splitlines():
                if "tcgen05.mma" in ln:
                    s = ln.strip()[:140]
                    if s not in ptx_s: ptx_s.append(s)
        except Exception as e:
            ptx_s = [str(e)]
        out["e2m1_dot_scaled_sum480"] = {"ptx": ptx_s[:3], "ratios": {k: v["ratio"] for k, v in e2m1_sum.items()}, "raw": e2m1_sum}

        # Also probe single-term 1.0 + 32*2^-p inside ONE MXFP8 (e4m3fn) tl.dot_scaled!
        try:
            @triton.jit
            def probe_scaled_mxfp8(A_ptr, B_ptr, SA_ptr, SB_ptr, C_ptr, BK_E: tl.constexpr):
                om = tl.arange(0, 128); ok = tl.arange(0, BK_E); on = tl.arange(0, 64)
                a = tl.load(A_ptr + om[:, None]*BK_E + ok[None, :])
                b = tl.load(B_ptr + ok[:, None]*64 + on[None, :])
                sa = tl.load(SA_ptr + om[:, None]*(BK_E//32) + tl.arange(0, BK_E//32)[None, :])
                sb = tl.load(SB_ptr + on[:, None]*(BK_E//32) + tl.arange(0, BK_E//32)[None, :])
                c = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3")
                tl.store(C_ptr + om[:, None]*64 + on[None, :], c)
            BK_E = 512; NBE = BK_E // 32
            Ae = torch.zeros((128, BK_E), device=dev, dtype=torch.float8_e4m3fn)
            Be = torch.zeros((BK_E, 64), device=dev, dtype=torch.float8_e4m3fn)
            SAe = torch.full((128, NBE), 127, device=dev, dtype=torch.uint8)
            SBe = torch.full((64, NBE), 127, device=dev, dtype=torch.uint8)
            Ae[0, 0] = 1.0; Be[0, 0] = 1.0
            Ae[0, 32:] = 1.0; Be[32:, 0] = 1.0
            mxfp8_sum = {}
            for p in range(20, 29):
                e1 = p // 2; e2 = p - e1
                SAe[0, 1:] = 127 - e1; SBe[0, 1:] = 127 - e2
                k8 = probe_scaled_mxfp8[(1,)](Ae, Be, SAe, SBe, C, BK_E=BK_E)
                got = float(C[0, 0].item()) - 1.0
                exact = 480.0 * (2.0 ** (-p))
                mxfp8_sum[str(p)] = round(got / exact, 4)
            out["mxfp8_dot_scaled_sum480"] = mxfp8_sum
        except Exception as e:
            out["mxfp8_dot_scaled_sum480"] = f"ERR:{e}"

    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(image=image, gpu="H100", timeout=180)
def run_h100() -> dict:
    return _run_m17()


@app.function(image=image, gpu="B200", timeout=180)
def run_b200() -> dict:
    return _run_m17()


@app.local_entrypoint()
def main():
    h = run_h100.spawn()
    b = run_b200.spawn()
    rh = h.get(); rb = b.get()
    base = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results")
    (base / "exp_m17_fp4_cublas_h100.json").write_text(json.dumps(rh, indent=2))
    (base / "exp_m17_fp4_cublas_b200.json").write_text(json.dumps(rb, indent=2))
    print("Saved M17 H100 & B200!")
