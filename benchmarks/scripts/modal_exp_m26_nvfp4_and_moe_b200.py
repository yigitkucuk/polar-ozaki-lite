"""
EXPERIMENT M26 (v9):
1. Complete Blackwell B200 NVFP4 (kind::mxf4nvf4.block_scale.block16) accumulator bit-width probe
   ALL the way to p=34 using STRICTLY NORMAL E4M3 scales (SA, SB in [2^-6, 2^8], zero underflow!)
   plus e2m1 big=4.0 (0x06) vs small=0.5 (0x01): ratio = (4*4*2^16) / (0.5*0.5*2^-12) = 2^34!
   Tests: 1-elem-per-block (1023 terms), 16-elem-per-block (4080 terms), and negative RTZ (-big + 1023*small)!
2. Batched MoE Expert Muon Orthogonalization ([E, n, m]) on B200 CUDA Graphs:
   DeepSeek-V4 / Kimi K3 / GLM-5 / Qwen3.8-Next style expert batches:
   [64, 1024, 4096], [32, 1024, 8192], [16, 2048, 8192], [16, 2048, 16384], [8, 2048, 16384]
   Comparing Stock Polar Express (T=5), CuTeDSL PS3-55, and Native CuTeDSL OzL (S=2^16),
   with exact sqrt(n) norm verification!
"""
import json, pathlib, modal

app = modal.App("oz-m26-nvfp4-moe-b200")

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


@app.function(image=image, gpu="B200", timeout=420)
def run_m26() -> dict:
    import sys, torch, triton, triton.language as tl
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    out = {"gpu": torch.cuda.get_device_name(0)}
    print(f"GPU: {out['gpu']}", flush=True)

    # ===== PART 1: NVFP4 STRICTLY NORMAL SCALE PROBE (p=20..34) =====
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

    # Helper: encode big and small using strictly normal E4M3 scales in [2^-6, 2^8]
    # e2m1 codes: 0x01 = 0.5, 0x02 = 1.0, 0x04 = 2.0, 0x06 = 4.0, 0x0E = -4.0
    # big = 4.0 * 2^8 * 4.0 * 2^8 = 2^20 (wait: check exact e2m1: 0x06 is 4.0, 0x0E is -4.0!)
    # Small uses 0.5 * 0.5 = 2^-2 -> relative to big = 2^20, term = 2^-(p_big + e1 + e2 + 2)
    def pick_scales(p):
        # Need big_exp - small_exp = p, where:
        # big_exp = sa0 + sb0 + 2*mag0, small_exp = -(sa1 + sb1) + 2*mag1
        # Use sa0=sb0 in [0..8], mag0=2 (4.0, product 2^4) => big up to 2^20
        # Use sa1=sb1 in [0..6] (strictly normal E4M3!), mag1=-1 (0.5, product 2^-2) => small down to 2^-14
        # First keep big=2^16 (sa0=sb0=7, mag0=1 => 2.0*128*2.0*128 = 2^16), check p<=34
        # Better: fix big_scale = 2^20 (sa0=8, sb0=8, e2m1=4.0 -> 0x06) and adjust small scales
        # Verify: 256.0 * 4.0 = 1024.0; 1024.0 * 1024.0 = 1048576.0 = 2^20 (exact in FP32!)
        need_small_exp = 20 - p  # e.g. p=24 => small = 2^-4; p=34 => small = 2^-14
        # Try mag1 = 0x01 (0.5 -> -1 each, -2 total), so need -(sa1 + sb1) = need_small_exp + 2
        if need_small_exp <= -2:
            tot = -(need_small_exp + 2)  # >= 0
            e1 = tot // 2; e2 = tot - e1
            assert e1 <= 6 and e2 <= 6, f"p={p}: {e1}, {e2}"
            return (0x06, 256.0, 256.0, 2.0**20), (0x01, 2.0**(-e1), 2.0**(-e2), 2.0**(need_small_exp))
        raise ValueError(p)

    # First verify 0x06 = 4.0 and 0x01 = 0.5 and 0x0E = -4.0 on a sanity check!
    KT_B = 1024 * 8; NB = 1024
    Ab = torch.zeros((128, KT_B), device=dev, dtype=torch.uint8)
    Bb = torch.zeros((KT_B, 64), device=dev, dtype=torch.uint8)
    SA = torch.full((128, NB), 1.0, device=dev, dtype=torch.float8_e4m3fn)
    SB = torch.full((64, NB), 1.0, device=dev, dtype=torch.float8_e4m3fn)
    C = torch.empty((128, 64), device=dev, dtype=torch.float32)

    # Sanity check e2m1 encoding
    sanity = {}
    for name, byte in [("0x01", 0x01), ("0x02", 0x02), ("0x04", 0x04), ("0x06", 0x06), ("0x0E", 0x0E)]:
        Ab.zero_(); Bb.zero_(); SA.fill_(1.0); SB.fill_(1.0)
        Ab[0, 0] = byte; Bb[0, 0] = 0x02
        probe_nvfp4[(1,)](Ab, Bb, SA, SB, C, KT_BYTES=KT_B, BK_BYTES=64)
        sanity[name] = float(C[0, 0].item())
    out["e2m1_sanity"] = sanity
    print("E2M1 sanity:", sanity, flush=True)

    # Sub-test 1a: 1 elem/block, 1023 terms, positive
    Ab.zero_(); Bb.zero_()
    for blk in range(1, NB):
        Ab[0, blk*8] = 0x01; Bb[blk*8, 0] = 0x01
    Ab[0, 0] = 0x06; Bb[0, 0] = 0x06
    SA.fill_(1.0); SB.fill_(1.0)
    nv_1per = {}
    for p in range(22, 35):
        (_, sa0, sb0, big_v), (_, sa1, sb1, sm_v) = pick_scales(p)
        SA[0, 0] = sa0; SB[0, 0] = sb0
        SA[0, 1:] = sa1; SB[0, 1:] = sb1
        k_n = probe_nvfp4[(1,)](Ab, Bb, SA, SB, C, KT_BYTES=KT_B, BK_BYTES=64)
        got = float(C[0, 0].item()) - big_v
        exact = (NB - 1) * sm_v
        nv_1per[str(p)] = round(got / exact, 4)
    out["nvfp4_1perblock_1023_pos"] = nv_1per
    out["nvfp4_ptx"] = [ln.strip() for ln in k_n.asm.get("ptx", "").splitlines() if "tcgen05.mma" in ln][:4]
    print("NVFP4 1per pos:", nv_1per, flush=True)

    # Sub-test 1b: 1 elem/block, 1023 terms, NEGATIVE (-big + 1023*small)
    Ab[0, 0] = 0x0E  # -4.0
    nv_neg = {}
    for p in range(22, 35):
        (_, sa0, sb0, big_v), (_, sa1, sb1, sm_v) = pick_scales(p)
        SA[0, 0] = sa0; SB[0, 0] = sb0
        SA[0, 1:] = sa1; SB[0, 1:] = sb1
        probe_nvfp4[(1,)](Ab, Bb, SA, SB, C, KT_BYTES=KT_B, BK_BYTES=64)
        got = float(C[0, 0].item()) + big_v
        exact = (NB - 1) * sm_v
        nv_neg[str(p)] = round(got / exact, 4)
    out["nvfp4_1perblock_1023_neg"] = nv_neg
    print("NVFP4 1per neg:", nv_neg, flush=True)

    # Sub-test 1c: 16 elems/block (packed 0x11 = two 0.5 nibbles per byte!) across 255 blocks = 4080 terms
    KT_B16 = 256 * 8; NB16 = 256
    Ab16 = torch.zeros((128, KT_B16), device=dev, dtype=torch.uint8)
    Bb16 = torch.zeros((KT_B16, 64), device=dev, dtype=torch.uint8)
    SA16 = torch.full((128, NB16), 1.0, device=dev, dtype=torch.float8_e4m3fn)
    SB16 = torch.full((64, NB16), 1.0, device=dev, dtype=torch.float8_e4m3fn)
    Ab16[0, 0] = 0x06; Bb16[0, 0] = 0x06
    for blk in range(1, NB16):
        Ab16[0, blk*8:(blk+1)*8] = 0x11
        Bb16[blk*8:(blk+1)*8, 0] = 0x11
    nv_16per = {}
    for p in range(22, 35):
        (_, sa0, sb0, big_v), (_, sa1, sb1, sm_v) = pick_scales(p)
        SA16[0, 0] = sa0; SB16[0, 0] = sb0
        SA16[0, 1:] = sa1; SB16[0, 1:] = sb1
        probe_nvfp4[(1,)](Ab16, Bb16, SA16, SB16, C, KT_BYTES=KT_B16, BK_BYTES=64)
        got = float(C[0, 0].item()) - big_v
        exact = (NB16 - 1) * 16 * sm_v
        nv_16per[str(p)] = round(got / exact, 4)
    out["nvfp4_16perblock_4080_pos"] = nv_16per
    print("NVFP4 16per pos:", nv_16per, flush=True)

    # ===== PART 2: BATCHED MoE EXPERT MUON ORTHOGONALIZATION ([E, n, m]) =====
    # Exact Polar Express 5-step coefficients (matching M19 / modded-nanogpt!)
    PE_COEFFS = [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739,  -2.808917465908714,  0.5000178451051316),
        (3.8916678022926607, -2.772484153217685,  0.5060648178503393),
        (3.285753657755655,  -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ]

    # Check if triton fused split works on 3D [E, n, n]
    import triton
    @triton.jit
    def split_s_3d(G32_ptr, Gh_ptr, Gl_ptr, N_EL, S: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_EL
        v = tl.load(G32_ptr + offs, mask=m)
        h = v.to(tl.float16)
        l = ((v - h.to(tl.float32)) * S).to(tl.float16)
        tl.store(Gh_ptr + offs, h, mask=m)
        tl.store(Gl_ptr + offs, l, mask=m)

    def bench_cg(fn, warmup=12, reps=60):
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        torch.cuda.synchronize()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
        ev[0].record()
        for i in range(reps):
            g.replay()
            ev[i + 1].record()
        torch.cuda.synchronize()
        ts = [ev[i].elapsed_time(ev[i + 1]) for i in range(reps)]
        ts.sort()
        return round(ts[len(ts) // 2], 4)

    moe = {}
    for (E, n, m) in [
        (64, 1024, 4096),
        (32, 1024, 8192),
        (16, 2048, 8192),
        (16, 2048, 16384),
        (8, 2048, 16384),
        (32, 1024, 16384),
    ]:
        X = torch.randn(E, n, m, device=dev, dtype=torch.float16)
        nrm = X.float().norm(dim=(1, 2), keepdim=True).clamp_min(1e-7)
        X = (X.float() / nrm).to(torch.float16).contiguous()

        # Pre-alloc buffers
        A = torch.empty((E, n, n), device=dev, dtype=torch.float16)
        A2 = torch.empty((E, n, n), device=dev, dtype=torch.float16)
        B_pe = torch.empty((E, n, n), device=dev, dtype=torch.float16)
        Xp = torch.empty((E, n, m), device=dev, dtype=torch.float16)
        Xp2 = torch.empty((E, n, m), device=dev, dtype=torch.float16)

        G32 = torch.empty((E, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((E, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((E, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((E, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((E, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        Y32 = torch.empty((E, n, n), device=dev, dtype=torch.float32)
        Y = torch.empty((E, n, n), device=dev, dtype=torch.float16)
        M_buf = torch.empty((E, n, n), device=dev, dtype=torch.float16)
        out_ps = torch.empty((E, n, m), device=dev, dtype=torch.float16)
        out_oz = torch.empty((E, n, m), device=dev, dtype=torch.float16)
        X1 = torch.empty((E, n, m), device=dev, dtype=torch.float16)
        I_e = torch.eye(n, device=dev, dtype=torch.float16).unsqueeze(0).expand(E, -1, -1).contiguous()

        def run_pe_stock():
            cur, nxt = X, Xp
            for idx, (a, b, c) in enumerate(PE_COEFFS):
                torch.bmm(cur, cur.mT, out=A)
                torch.bmm(A, A, out=A2)
                # exact: B = a*I + b*A + c*A2 (zero wasted matmul!)
                B_pe.copy_(A2); B_pe.mul_(c)
                B_pe.add_(A, alpha=b)
                B_pe.diagonal(dim1=1, dim2=2).add_(a)
                out_t = Xp2 if idx == 4 else (Xp if cur is X else Xp2)
                if cur is Xp: out_t = Xp2
                elif cur is Xp2: out_t = Xp
                torch.bmm(B_pe, cur, out=out_t)
                cur = out_t
            return cur

        def run_ps3():
            gemm_symmetric(X, X.mT, out=w1[0])
            for dst, src, add, a, b, c in PS3_55[0][1]:
                gemm_symmetric_fused_out(w1[src], w1[src], w1[dst], C=w1[add], alpha=float(a), beta=float(b), diag=float(c))
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(B1, X, out=X1, tuned=False)
            gemm_symmetric(X1, X1.mT, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, X1, out=out_ps, tuned=False)
            return out_ps

        n_el = E * n * n
        S = 65536.0
        def run_ozl():
            gemm_symmetric(X, X.mT, out=G32)
            split_s_3d[(triton.cdiv(n_el, 1024),)](G32, G0h, G0l, n_el, S=S, BLOCK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=Y32, tuned=False)
            gemm_add(G0l, B1, C=Y32, alpha=1.0/S, beta=1.0, out=Y, tuned=False)
            gemm_symmetric(B1, Y, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=M_buf, tuned=False)
            gemm(M_buf, X, out=out_oz, tuned=False)
            return out_oz

        # Verify output norms against sqrt(n)!
        o_pe = run_pe_stock(); o_ps = run_ps3(); o_oz = run_ozl()
        n_pe = float(o_pe[0].float().norm().item())
        n_ps = float(o_ps[0].float().norm().item())
        n_oz = float(o_oz[0].float().norm().item())
        # Verify batched PE coeffs (check exact Polar Express convergence!)
        target = n ** 0.5
        t_pe = bench_cg(run_pe_stock)
        t_ps = bench_cg(run_ps3)
        t_oz = bench_cg(run_ozl)
        moe[f"{E}x{n}x{m}"] = {
            "PE_ms": t_pe, "PS3_ms": t_ps, "OzL_ms": t_oz,
            "x_vs_PE": round(t_pe / t_oz, 2), "x_vs_PS3": round(t_ps / t_oz, 2),
            "norm_target": round(target, 2), "norm_pe": round(n_pe, 2),
            "norm_ps": round(n_ps, 2), "norm_oz": round(n_oz, 2),
        }
        print(f"MOE [{E:2d}x{n}x{m:5d}]: PE={t_pe:7.3f} PS3={t_ps:6.3f} OzL={t_oz:6.3f} | {t_pe/t_oz:.2f}x PE, {t_ps/t_oz:.2f}x PS3 | norms {n_pe:.1f}/{n_ps:.1f}/{n_oz:.1f} (tgt {target:.1f})", flush=True)

    out["moe_batched"] = moe
    return out


@app.local_entrypoint()
def main():
    res = run_m26.remote()
    out_p = pathlib.Path(__file__).parent / "modal_results" / "exp_m26_nvfp4_moe_b200.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p}")
