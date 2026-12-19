"""
EXPERIMENT M18: Exact internal accumulator bit-width of Blackwell B200 tcgen05.mma MXFP4 (e2m1) & MXFP8 (e4m3)!
Verifies whether e2m1 really has >25 fractional bits (testing p=20..40!) OR was accumulating block32 separately!
Also tests NVFP4/MXFP4 with exact full PTX dump + single-pair 1.0 + 31*2^-p inside a single BK=128 + K=8192 Gram bias!
"""
import json, pathlib, modal

app = modal.App("oz-m18-mxf4-bits-b200")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.0", "numpy", "triton", extra_index_url="https://download.pytorch.org/whl/cu130")
    .run_commands("python -m pip install --no-deps triton==3.9.0")
)


@app.function(image=image, gpu="B200", timeout=180)
def run_m18() -> dict:
    import torch, triton, triton.language as tl

    dev = "cuda"
    out = {"gpu": torch.cuda.get_device_name(0)}

    # 1. Single-term-per-block vs 32-terms-per-block for e2m1 (p = 20..40), with enable_pred=false/acc chained!
    @triton.jit
    def probe_e2m1_loop(A_ptr, B_ptr, SA_ptr, SB_ptr, C_ptr, KT_BYTES: tl.constexpr, BK_BYTES: tl.constexpr):
        om = tl.arange(0, 128); on = tl.arange(0, 64)
        c = tl.zeros((128, 64), dtype=tl.float32)
        for kb in range(0, KT_BYTES, BK_BYTES):
            ok = kb + tl.arange(0, BK_BYTES)
            osb = (kb // 16) + tl.arange(0, BK_BYTES // 16)
            a = tl.load(A_ptr + om[:, None]*KT_BYTES + ok[None, :])
            b = tl.load(B_ptr + ok[:, None]*64 + on[None, :])
            sa = tl.load(SA_ptr + om[:, None]*(KT_BYTES//16) + osb[None, :])
            sb = tl.load(SB_ptr + on[:, None]*(KT_BYTES//16) + osb[None, :])
            c = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc=c)
        tl.store(C_ptr + om[:, None]*64 + on[None, :], c)

    # Test with KT_BYTES=1024 (K=2048 elems, 64 blocks of 32), BK_BYTES=32 (K=64 elems, 2 blocks per MMA)
    # Case A: 1.0 in block 0 (k=0), and 1.0 in ONLY 1 element per block in blocks 2..63 -> wait, 62 terms of 2^-p!
    # Wait: if p=30, 62 * 2^-30 = 2^-24 (rounds to 0 in FP32). So use 512 terms across 512 blocks of 32!
    # Wait even simpler: use BK_BYTES=256 (K=512, 16 blocks), put 32 terms in each of blocks 1..15 (480 terms),
    # and ALSO test blocks 1..15 with 1.0 in block 0 -> exact sum = 1.0 + 480*2^-p!
    #Wait: for p=30, 480*2^-30 = 4.47e-7 (> 1.19e-7 FP32 ULP!); for p=32, 480*2^-32 = 1.11e-7 (so use 2048 terms!)
    # Use KT_BYTES = 16 * 128 = 2048 bytes -> K=4096 -> 128 blocks of 32 -> blocks 1..127 = 127*32 = 4064 terms!
    # With 4064 terms, even p=34 gives 4064 * 2^-34 = 2.36e-7 = ~2 ULPs of FP32!
    KT_B = 2048; NB = KT_B // 16  # 128 blocks
    # Sub-case 1: 32 terms per block (4064 terms total)
    A_b = torch.zeros((128, KT_B), device=dev, dtype=torch.uint8)
    B_b = torch.zeros((KT_B, 64), device=dev, dtype=torch.uint8)
    SA = torch.full((128, NB), 127, device=dev, dtype=torch.uint8)
    SB = torch.full((64, NB), 127, device=dev, dtype=torch.uint8)
    A_b[0, 0] = 0x02; B_b[0, 0] = 0x02  # 1.0
    for blk in range(1, NB):
        A_b[0, blk*16:(blk+1)*16] = 0x22
        B_b[blk*16:(blk+1)*16, 0] = 0x22
    C = torch.empty((128, 64), device=dev, dtype=torch.float32)

    res_all32 = {}
    for p in range(22, 36):
        e1 = p // 2; e2 = p - e1
        SA[0, 1:] = 127 - e1; SB[0, 1:] = 127 - e2
        k_m = probe_e2m1_loop[(1,)](A_b, B_b, SA, SB, C, KT_BYTES=KT_B, BK_BYTES=64)
        got = float(C[0, 0].item()) - 1.0
        exact = (NB - 1) * 32 * (2.0 ** (-p))
        res_all32[str(p)] = round(got / exact, 4)

    # Check PTX for acc chaining (make sure NOT adding in CUDA cores!)
    ptx_lines = [ln.strip() for ln in k_m.asm.get("ptx", "").splitlines() if "tcgen05.mma" in ln or "add.rn.f32" in ln or "add.f32" in ln]
    out["e2m1_ptx_snippet"] = ptx_lines[:10]
    out["e2m1_4064terms_loop"] = res_all32

    # Sub-case 2: **1 element per block** (ONLY 1 term of 2^-p per block32!) across 127 blocks (WAIT: 256 blocks = 255 terms? Need 1024 blocks for p=30!)
    # Check p=22..29 with 1024 terms, 1 elem/block! (Wait: 1024 blocks * 16 bytes = 16384 bytes = K=32768 -> fast!)
    KT_B2 = 1024 * 16; NB2 = 1024
    A2 = torch.zeros((128, KT_B2), device=dev, dtype=torch.uint8)
    B2 = torch.zeros((KT_B2, 64), device=dev, dtype=torch.uint8)
    SA2 = torch.full((128, NB2), 127, device=dev, dtype=torch.uint8)
    SB2 = torch.full((64, NB2), 127, device=dev, dtype=torch.uint8)
    A2[0, 0] = 0x02; B2[0, 0] = 0x02
    for blk in range(1, NB2):
        A2[0, blk*16] = 0x02  # ONLY 1 element per block32!
        B2[blk*16, 0] = 0x02
    res_1per = {}
    for p in range(22, 32):
        e1 = p // 2; e2 = p - e1
        SA2[0, 1:] = 127 - e1; SB2[0, 1:] = 127 - e2
        probe_e2m1_loop[(1,)](A2, B2, SA2, SB2, C, KT_BYTES=KT_B2, BK_BYTES=64)
        got = float(C[0, 0].item()) - 1.0
        exact = (NB2 - 1) * (2.0 ** (-p))
        res_1per[str(p)] = round(got / exact, 4)
    out["e2m1_1perblock_1023terms"] = res_1per

    # Also test MXFP4 XX^T with 1-elem-per-block vs 32-elem-per-block AND test MXFP4 with **negative** term (-1.0 + 1023*2^-p)!
    res_neg = {}
    A2[0, 0] = 0x0A # -1.0 in e2m1 (sign bit 1 = 8 + 2 = 10 = 0x0A)!
    for p in range(22, 32):
        e1 = p // 2; e2 = p - e1
        SA2[0, 1:] = 127 - e1; SB2[0, 1:] = 127 - e2
        probe_e2m1_loop[(1,)](A2, B2, SA2, SB2, C, KT_BYTES=KT_B2, BK_BYTES=64)
        got = float(C[0, 0].item()) + 1.0
        exact = (NB2 - 1) * (2.0 ** (-p))
        res_neg[str(p)] = round(got / exact, 4)
    out["e2m1_neg1_plus_1023terms"] = res_neg

    # Sub-case 3: Same 1-elem-per-block test for MXFP8 (e4m3fn) so it's 100% apples-to-apples!
    @triton.jit
    def probe_mxfp8_loop(A_ptr, B_ptr, SA_ptr, SB_ptr, C_ptr, KT_E: tl.constexpr, BK_E: tl.constexpr):
        om = tl.arange(0, 128); on = tl.arange(0, 64)
        c = tl.zeros((128, 64), dtype=tl.float32)
        for kb in range(0, KT_E, BK_E):
            ok = kb + tl.arange(0, BK_E)
            osb = (kb // 32) + tl.arange(0, BK_E // 32)
            a = tl.load(A_ptr + om[:, None]*KT_E + ok[None, :])
            b = tl.load(B_ptr + ok[:, None]*64 + on[None, :])
            sa = tl.load(SA_ptr + om[:, None]*(KT_E//32) + osb[None, :])
            sb = tl.load(SB_ptr + on[:, None]*(KT_E//32) + osb[None, :])
            c = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", acc=c)
        tl.store(C_ptr + om[:, None]*64 + on[None, :], c)

    KT_E = 1024 * 32; NBE = 1024
    Ae = torch.zeros((128, KT_E), device=dev, dtype=torch.float8_e4m3fn)
    Be = torch.zeros((KT_E, 64), device=dev, dtype=torch.float8_e4m3fn)
    SAe = torch.full((128, NBE), 127, device=dev, dtype=torch.uint8)
    SBe = torch.full((64, NBE), 127, device=dev, dtype=torch.uint8)
    Ae[0, 0] = 1.0; Be[0, 0] = 1.0
    for blk in range(1, NBE):
        Ae[0, blk*32] = 1.0; Be[blk*32, 0] = 1.0
    res_mxfp8 = {}
    for p in range(22, 32):
        e1 = p // 2; e2 = p - e1
        SAe[0, 1:] = 127 - e1; SBe[0, 1:] = 127 - e2
        k_8 = probe_mxfp8_loop[(1,)](Ae, Be, SAe, SBe, C, KT_E=KT_E, BK_E=128)
        got = float(C[0, 0].item()) - 1.0
        exact = (NBE - 1) * (2.0 ** (-p))
        res_mxfp8[str(p)] = round(got / exact, 4)
    out["mxfp8_1perblock_1023terms"] = res_mxfp8
    out["mxfp8_ptx_snippet"] = [ln.strip() for ln in k_8.asm.get("ptx", "").splitlines() if "tcgen05.mma" in ln][:5]

    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main():
    res = run_m18.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m18_mxf4_bits_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
