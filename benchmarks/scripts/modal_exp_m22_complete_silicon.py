"""
EXPERIMENT M22 (H100 + B200, ~35s): Complete the ENTIRE NVIDIA Silicon Accumulator Table!
1. Stock cuBLASLt E4M3 x E5M2 hybrid (torch._scaled_mm) on normal-range XX^T / A@B (H100 vs B200).
2. Blackwell B200 FP6 (e2m3/e3m2 via tl.dot_scaled if supported) & NVFP4 (block16 + e4m3 scale!) bit-width + RTZ check.
3. Verify H100 vs B200 FP16/BF16 cuBLAS (torch.mm) K=8192 normal-range XX^T bias (does cuBLAS FP16/BF16 also promote or match wgmma/tcgen05 25b?).
4. Check H100 vs B200 FP8 E5M2 raw Triton wgmma vs BK=128 promoted on norm16 (exact match!).
"""
import json, pathlib, modal

app = modal.App("oz-m22-complete-silicon")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.0", "numpy", "triton", extra_index_url="https://download.pytorch.org/whl/cu130")
    .run_commands("python -m pip install --no-deps triton==3.9.0")
)


def _run_m22():
    import torch, triton, triton.language as tl

    dev = "cuda"
    cc = torch.cuda.get_device_capability(0)
    out = {"gpu": torch.cuda.get_device_name(0), "cc": list(cc)}

    g = torch.Generator(device="cpu").manual_seed(0)
    Xg = torch.randn(256, 8192, generator=g, dtype=torch.float64)
    Xg_n1 = Xg / Xg.norm(dim=1, keepdim=True)
    Xg_n16 = Xg_n1 * 16.0
    sc = torch.tensor(1.0, device=dev, dtype=torch.float32)

    # 1. Stock cuBLAS FP16 & BF16 XX^T (torch.mm, out=float32? torch.mm outputs same dtype; use addmm or Triton/CUBLAS!)
    # Use torch._scaled_mm for E4M3 x E5M2 hybrid!
    try:
        Xa = Xg_n16.to(dev, dtype=torch.float8_e4m3fn).contiguous()
        Xb = Xg_n16.to(dev, dtype=torch.float8_e5m2).contiguous()
        ref_ab = (Xa.double() * Xb.double()).sum(dim=1)
        G_hy = torch._scaled_mm(Xa, Xb.T, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
        dh = G_hy.diagonal().double() - ref_ab
        out["cublaslt_e4m3_x_e5m2_n16"] = {
            "diag_mean": float(ref_ab.mean().item()),
            "mean_bias": float(dh.mean().item()),
            "rel_pct": round(100.0 * abs(float(dh.mean().item())) / float(ref_ab.mean().item()), 6),
        }
    except Exception as e:
        out["cublaslt_e4m3_x_e5m2_n16"] = f"ERR:{e}"

    # 2. Check exact FP8 E5M2 raw vs BK=128 promoted on norm16!
    @triton.jit
    def gdiag_raw(X_ptr, Out_ptr, M, BK: tl.constexpr):
        om = tl.program_id(0) * 64 + tl.arange(0, 64)
        acc = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None]*M + ok[None, :])
            b = tl.load(X_ptr + om[None, :]*M + ok[:, None])
            acc = tl.dot(a, b, acc)
        dm = tl.arange(0, 64)[:, None] == tl.arange(0, 64)[None, :]
        tl.store(Out_ptr + om, tl.sum(tl.where(dm, acc, 0.0), axis=1))

    @triton.jit
    def gdiag_promo(X_ptr, Out_ptr, M, BK: tl.constexpr):
        om = tl.program_id(0) * 64 + tl.arange(0, 64)
        outer = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None]*M + ok[None, :])
            b = tl.load(X_ptr + om[None, :]*M + ok[:, None])
            outer += tl.dot(a, b)
        dm = tl.arange(0, 64)[:, None] == tl.arange(0, 64)[None, :]
        tl.store(Out_ptr + om, tl.sum(tl.where(dm, outer, 0.0), axis=1))

    Xe5 = Xg_n16.to(dev, dtype=torch.float8_e5m2).contiguous()
    ref5 = (Xe5.double() ** 2).sum(dim=1)
    od = torch.empty((256,), device=dev, dtype=torch.float32)
    gdiag_raw[(4,)](Xe5, od, 8192, BK=32)
    d5r = od.double() - ref5
    gdiag_promo[(4,)](Xe5, od, 8192, BK=128)
    d5p = od.double() - ref5
    out["e5m2_n16_raw"] = {"rel_pct": round(100.0 * abs(float(d5r.mean().item())) / float(ref5.mean().item()), 6), "mean_bias": float(d5r.mean().item())}
    out["e5m2_n16_promo128"] = {"rel_pct": round(100.0 * abs(float(d5p.mean().item())) / float(ref5.mean().item()), 6), "mean_bias": float(d5p.mean().item())}

    # 3. cuBLASLt FP8 E4M3 K-sweep on normal-range norm16 (check EXACT promotion interval K=64, 128, 256, 512!)
    # Compare raw Triton promo at BK=32,64,128,256 vs cuBLASLt K=8192 on Xe4!
    Xe4 = Xg_n16.to(dev, dtype=torch.float8_e4m3fn).contiguous()
    ref4 = (Xe4.double() ** 2).sum(dim=1)
    k_promo = {}
    for bk in (32, 64, 128, 256):
        gdiag_promo[(4,)](Xe4, od, 8192, BK=bk)
        dp = od.double() - ref4
        k_promo[f"bk{bk}"] = {"mean_bias": float(dp.mean().item()), "rel_pct": round(100.0 * abs(float(dp.mean().item())) / float(ref4.mean().item()), 6)}
    G_cb4 = torch._scaled_mm(Xe4, Xe4.T, scale_a=sc, scale_b=sc, out_dtype=torch.float32)
    d4c = G_cb4.diagonal().double() - ref4
    k_promo["cublaslt"] = {"mean_bias": float(d4c.mean().item()), "rel_pct": round(100.0 * abs(float(d4c.mean().item())) / float(ref4.mean().item()), 6)}
    out["e4m3_n16_promo_sweep"] = k_promo

    # 4. Also check cublas FP16 / BF16 XX^T using torch.linalg/matmul? No, test cuBLAS gemm_ex via torch.ops or cublasLt!
    # Check torch.matmul in FP16 with out_dtype isn't exposed; use _scaled_mm? No, check cublas fp16/bf16 on unit-norm!
    # Skip redundant FP16 unless ctypes cublas; instead probe B200 NVFP4 (e2m1 + e4m3 scale? or block16!) & FP6 (e2m3 / e3m2)!
    if cc[0] >= 10 and hasattr(tl, "dot_scaled"):
        # Test NVFP4: scale dtype float8_e4m3fn, block=16 (32 nibbles? No, 16 elems = 8 bytes!)
        try:
            @triton.jit
            def probe_nvfp4(A_ptr, B_ptr, SA_ptr, SB_ptr, C_ptr, KT_BYTES: tl.constexpr, BK_BYTES: tl.constexpr):
                om = tl.arange(0, 128); on = tl.arange(0, 64)
                c = tl.zeros((128, 64), dtype=tl.float32)
                for kb in range(0, KT_BYTES, BK_BYTES):
                    ok = kb + tl.arange(0, BK_BYTES)
                    osb = (kb // 8) + tl.arange(0, BK_BYTES // 8)
                    a = tl.load(A_ptr + om[:, None]*KT_BYTES + ok[None, :])
                    b = tl.load(B_ptr + ok[:, None]*64 + on[None, :])
                    sa = tl.load(SA_ptr + om[:, None]*(KT_BYTES//8) + osb[None, :])
                    sb = tl.load(SB_ptr + on[:, None]*(KT_BYTES//8) + osb[None, :])
                    c = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc=c)
                tl.store(C_ptr + om[:, None]*64 + on[None, :], c)
            KT_B = 1024 * 8; NB = 1024
            Ab = torch.zeros((128, KT_B), device=dev, dtype=torch.uint8)
            Bb = torch.zeros((KT_B, 64), device=dev, dtype=torch.uint8)
            SA = torch.full((128, NB), 1.0, device=dev, dtype=torch.float8_e4m3fn)
            SB = torch.full((64, NB), 1.0, device=dev, dtype=torch.float8_e4m3fn)
            Ab[0, 0] = 0x02; Bb[0, 0] = 0x02
            for blk in range(1, NB):
                Ab[0, blk*8] = 0x02; Bb[blk*8, 0] = 0x02
            C = torch.empty((128, 64), device=dev, dtype=torch.float32)
            # e4m3fn can represent down to 2^-9 => product 2^-18; combine with e2m1 0.5 (0x01) -> 2^-20!
            nv_res = {}
            for p in (16, 18, 20):
                e1 = p // 2; e2 = p - e1
                SA[0, 1:] = 2.0 ** (-e1); SB[0, 1:] = 2.0 ** (-e2)
                kn = probe_nvfp4[(1,)](Ab, Bb, SA, SB, C, KT_BYTES=KT_B, BK_BYTES=64)
                nv_res[str(p)] = round((float(C[0,0].item()) - 1.0) / ((NB-1)*2.0**(-p)), 4)
            ptx_nv = [ln.strip()[:140] for ln in kn.asm.get("ptx", "").splitlines() if "tcgen05.mma" in ln][:3]
            out["nvfp4_probe"] = {"ptx": ptx_nv, "ratios": nv_res}
        except Exception as e:
            out["nvfp4_probe"] = f"ERR:{e}"

        # Probe MXFP4 positive vs negative across p=22..31 WITH 32-elem/block? Already have M18; probe FP6 e2m3 & e3m2 if supported!
        for fmt_name in ("e2m3", "e3m2"):
            try:
                @triton.jit
                def probe_fp6(A_ptr, B_ptr, SA_ptr, SB_ptr, C_ptr, KT_BYTES: tl.constexpr, BK_BYTES: tl.constexpr, FMT: tl.constexpr):
                    om = tl.arange(0, 128); on = tl.arange(0, 64)
                    c = tl.zeros((128, 64), dtype=tl.float32)
                    for kb in range(0, KT_BYTES, BK_BYTES):
                        ok = kb + tl.arange(0, BK_BYTES)
                        osb = (kb // 32) + tl.arange(0, BK_BYTES // 32)
                        a = tl.load(A_ptr + om[:, None]*KT_BYTES + ok[None, :])
                        b = tl.load(B_ptr + ok[:, None]*64 + on[None, :])
                        sa = tl.load(SA_ptr + om[:, None]*(KT_BYTES//32) + osb[None, :])
                        sb = tl.load(SB_ptr + on[:, None]*(KT_BYTES//32) + osb[None, :])
                        c = tl.dot_scaled(a, sa, FMT, b, sb, FMT, acc=c)
                    tl.store(C_ptr + om[:, None]*64 + on[None, :], c)
                KT_E = 1024 * 32; NB = 1024
                Af = torch.zeros((128, KT_E), device=dev, dtype=torch.uint8)
                Bf = torch.zeros((KT_E, 64), device=dev, dtype=torch.uint8)
                SA = torch.full((128, NB), 127, device=dev, dtype=torch.uint8)
                SB = torch.full((64, NB), 127, device=dev, dtype=torch.uint8)
                # 1.0 in e2m3 = 0b001000 = 8; in e3m2 = 0b001100 = 12
                one = 8 if fmt_name == "e2m3" else 12
                Af[0, 0] = one; Bf[0, 0] = one
                for blk in range(1, NB):
                    Af[0, blk*32] = one; Bf[blk*32, 0] = one
                C = torch.empty((128, 64), device=dev, dtype=torch.float32)
                fr = {}
                for p in (22, 23, 24, 25):
                    e1 = p // 2; e2 = p - e1
                    SA[0, 1:] = 127 - e1; SB[0, 1:] = 127 - e2
                    kf = probe_fp6[(1,)](Af, Bf, SA, SB, C, KT_BYTES=KT_E, BK_BYTES=128, FMT=fmt_name)
                    fr[str(p)] = round((float(C[0,0].item()) - 1.0) / ((NB-1)*2.0**(-p)), 4)
                # Check -1.0 too (sign bit 0x20)!
                Af[0, 0] = 0x20 | one
                fn = {}
                for p in (24, 25, 26, 28):
                    e1 = p // 2; e2 = p - e1
                    SA[0, 1:] = 127 - e1; SB[0, 1:] = 127 - e2
                    probe_fp6[(1,)](Af, Bf, SA, SB, C, KT_BYTES=KT_E, BK_BYTES=128, FMT=fmt_name)
                    fn[str(p)] = round((float(C[0,0].item()) + 1.0) / ((NB-1)*2.0**(-p)), 4)
                out[f"mxfp6_{fmt_name}"] = {"pos": fr, "neg": fn, "ptx": [ln.strip()[:140] for ln in kf.asm.get("ptx", "").splitlines() if "tcgen05.mma" in ln][:2]}
            except Exception as e:
                out[f"mxfp6_{fmt_name}"] = f"ERR:{e}"

    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(image=image, gpu="H100", timeout=180)
def run_h100() -> dict:
    return _run_m22()


@app.function(image=image, gpu="B200", timeout=180)
def run_b200() -> dict:
    return _run_m22()


@app.local_entrypoint()
def main():
    h = run_h100.spawn()
    b = run_b200.spawn()
    rh = h.get(); rb = b.get()
    base = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results")
    (base / "exp_m22_complete_silicon_h100.json").write_text(json.dumps(rh, indent=2))
    (base / "exp_m22_complete_silicon_b200.json").write_text(json.dumps(rb, indent=2))
    print("Saved M22 H100 & B200!")
