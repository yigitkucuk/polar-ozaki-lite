"""
EXPERIMENT M9: The Definitive Hopper (SM 9.0) vs. Blackwell (SM 10.0) M=64 Tensor Core Accumulator Rosetta Stone!
Probes FP16, BF16, TF32, FP8_E4M3, and FP8_E5M2 at M=64, N=64 (forcing WGMMA on H100 and tcgen05 on B200!)
AND compares exact PTX emitted + K-sweep (32, 64, 128, 256, 512, 1024, 4096, 8192) + Gram diagonal bias!
"""
import json, pathlib, modal

app = modal.App("oz-m9-m64-silicon-probe")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.0", "numpy", "triton", extra_index_url="https://download.pytorch.org/whl/cu130")
    .run_commands("python -m pip install --no-deps triton==3.9.0")
)


def _run_m9():
    import numpy as np, torch, triton, triton.language as tl

    dev = "cuda"
    gname = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {gname}, CC={cc}, torch={str(torch.__version__)}, triton={str(triton.__version__)}", flush=True)

    @triton.jit
    def m64_one_dot(A_ptr, B_ptr, C_ptr, BK: tl.constexpr, USE_TF32: tl.constexpr):
        om = tl.arange(0, 64)
        on = tl.arange(0, 64)
        ok = tl.arange(0, BK)
        a = tl.load(A_ptr + om[:, None] * BK + ok[None, :])
        b = tl.load(B_ptr + ok[:, None] * 64 + on[None, :])
        c = tl.zeros((64, 64), dtype=tl.float32)
        if USE_TF32:
            c = tl.dot(a, b, c, input_precision="tf32")
        else:
            c = tl.dot(a, b, c)
        tl.store(C_ptr + om[:, None] * 64 + on[None, :], c)

    @triton.jit
    def m64_kloop_dot(A_ptr, B_ptr, C_ptr, K_TOTAL, BK: tl.constexpr, USE_TF32: tl.constexpr):
        om = tl.arange(0, 64)
        on = tl.arange(0, 64)
        c = tl.zeros((64, 64), dtype=tl.float32)
        for k in range(0, K_TOTAL, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(A_ptr + om[:, None] * K_TOTAL + ok[None, :])
            b = tl.load(B_ptr + ok[:, None] * 64 + on[None, :])
            if USE_TF32:
                c = tl.dot(a, b, c, input_precision="tf32")
            else:
                c = tl.dot(a, b, c)
        tl.store(C_ptr + om[:, None] * 64 + on[None, :], c)

    def extract_mma_ptx(compiled):
        try:
            ptx = compiled.asm.get("ptx", "")
            hits = []
            for ln in ptx.splitlines():
                s = ln.strip()
                if any(k in s for k in ("wgmma.mma_async", "mma.sync", "tcgen05.mma")):
                    if s not in hits:
                        hits.append(s[:140])
            return hits[:4]
        except Exception as e:
            return [f"ERR:{e}"]

    def probe_m64(dt, name, BK=32, use_tf32=False):
        r = {"ptx": [], "single_bit_pos": {}, "single_bit_neg": {}, "sum_terms": {}, "kloop_bias": {}, "fp_gram_bias": {}}
        # Put small terms in A[0, j]*B[j, 0] for p in 11..28!
        max_e = 6 if name == "FP8_E4M3" else (14 if name == "FP8_E5M2" else 14)
        # Note: for E4M3fn min normal = 2^-6, subnormal = 2^-9 => min product = 2^-18!
        for p in range(11, 28):
            e1 = p // 2; e2 = p - e1
            if name == "FP8_E4M3" and e2 > 9:
                continue
            v1 = 2.0 ** (-e1); v2 = 2.0 ** (-e2)
            # 1 term (+1 + 2^-p)
            A = torch.zeros((64, BK), device=dev, dtype=torch.float32)
            B = torch.zeros((BK, 64), device=dev, dtype=torch.float32)
            A[0, 0] = 1.0; B[0, 0] = 1.0
            A[0, 1] = v1;  B[1, 0] = v2
            C = torch.empty((64, 64), device=dev, dtype=torch.float32)
            kern = m64_one_dot[(1,)](A.to(dt), B.to(dt), C, BK=BK, USE_TF32=use_tf32)
            if not r["ptx"]:
                r["ptx"] = extract_mma_ptx(kern)
            r["single_bit_pos"][str(p)] = float(C[0, 0].item()) - 1.0

            # Negative (-1 - 2^-p)
            A[0, 0] = -1.0; B[0, 0] = 1.0
            A[0, 1] = -v1;  B[1, 0] = v2
            m64_one_dot[(1,)](A.to(dt), B.to(dt), C, BK=BK, USE_TF32=use_tf32)
            r["single_bit_neg"][str(p)] = float(C[0, 0].item()) + 1.0

        # Sum (BK-1) small terms of 2^-p with 1.0 inside ONE M=64xBK dot!
        # THIS catches FP8 WGMMA 13/14-bit accumulator EXACTLY!
        for p in range(11, 27):
            e1 = p // 2; e2 = p - e1
            if name == "FP8_E4M3" and e2 > 9:
                continue
            v1 = 2.0 ** (-e1); v2 = 2.0 ** (-e2)
            A = torch.zeros((64, BK), device=dev, dtype=torch.float32)
            B = torch.zeros((BK, 64), device=dev, dtype=torch.float32)
            A[0, 0] = 1.0; B[0, 0] = 1.0
            for j in range(1, BK):
                A[0, j] = v1; B[j, 0] = v2
            C = torch.empty((64, 64), device=dev, dtype=torch.float32)
            m64_one_dot[(1,)](A.to(dt), B.to(dt), C, BK=BK, USE_TF32=use_tf32)
            got = float(C[0, 0].item()) - 1.0
            exact = (BK - 1) * (2.0 ** (-p))
            r["sum_terms"][str(p)] = {"got": got, "exact": exact, "ratio": round(got / exact, 4) if exact else 0.0}

        # K-loop promotion test: 1.0 + (K_TOTAL-1) terms of 2^-p across K_TOTAL = 128, 256, 512, 1024!
        # For FP8 E4M3, test p=14 (exact normal 2^-7 * 2^-7 = 2^-14!) and p=13 (2^-6*2^-7) and p=16 (2^-8*2^-8 subnormal)!
        # For FP16/BF16/TF32, test p=24 and p=25!
        k_tests = [13, 14, 15, 16, 17] if "FP8" in name else [23, 24, 25, 26]
        for p in k_tests:
            e1 = p // 2; e2 = p - e1
            if name == "FP8_E4M3" and e2 > 9: continue
            v1 = 2.0 ** (-e1); v2 = 2.0 ** (-e2)
            row = {}
            for KT in (BK, 2*BK, 4*BK, 16*BK):
                A = torch.zeros((64, KT), device=dev, dtype=torch.float32)
                B = torch.zeros((KT, 64), device=dev, dtype=torch.float32)
                A[0, 0] = 1.0; B[0, 0] = 1.0
                for j in range(1, KT):
                    A[0, j] = v1; B[j, 0] = v2
                C = torch.empty((64, 64), device=dev, dtype=torch.float32)
                m64_kloop_dot[(1,)](A.to(dt), B.to(dt), C, KT, BK=BK, USE_TF32=use_tf32)
                got = float(C[0, 0].item()) - 1.0
                exact = (KT - 1) * (2.0 ** (-p))
                row[str(KT)] = round(got / exact, 4) if exact else 0.0
            r["kloop_bias"][f"p={p}"] = row

        # Also test exact 1024 x 8192 XX^T log-3 Gram diagonal bias at M=64!
        # (Use unit-variance Gaussian m=8192 too so FP8 E4M3 doesn't underflow!)
        @triton.jit
        def gdiag64(X_ptr, Out_ptr, M, BK: tl.constexpr, USE_TF32: tl.constexpr):
            pm = tl.program_id(0)
            om = pm * 64 + tl.arange(0, 64)
            acc = tl.zeros((64, 64), dtype=tl.float32)
            for k in range(0, M, BK):
                ok = k + tl.arange(0, BK)
                a = tl.load(X_ptr + om[:, None] * M + ok[None, :])
                b = tl.load(X_ptr + om[None, :] * M + ok[:, None])
                if USE_TF32:
                    acc = tl.dot(a, b, acc, input_precision="tf32")
                else:
                    acc = tl.dot(a, b, acc)
            diag_mask = tl.arange(0, 64)[:, None] == tl.arange(0, 64)[None, :]
            tl.store(Out_ptr + om, tl.sum(tl.where(diag_mask, acc, 0.0), axis=1))

        g = torch.Generator(device="cpu").manual_seed(0)
        # Unit-row-norm Gaussian 256 x 8192 (diag == 1.0, NO underflow in FP8!)
        Xg = torch.randn(256, 8192, generator=g, dtype=torch.float64)
        Xg = Xg / Xg.norm(dim=1, keepdim=True)
        Xdt = Xg.to(dev, dtype=dt).contiguous()
        ref = (Xdt.double() ** 2).sum(dim=1)
        out_d = torch.empty((256,), device=dev, dtype=torch.float32)
        gk = gdiag64[(4,)](Xdt, out_d, 8192, BK=BK, USE_TF32=use_tf32)
        diff = out_d.double() - ref
        r["fp_gram_bias"]["gauss_256x8192"] = {
            "mean_bias": float(diff.mean().item()),
            "std_bias": float(diff.std().item()),
            "diag_mean": float(ref.mean().item()),
            "rel_pct": round(100.0 * abs(float(diff.mean().item())) / float(ref.mean().item()), 6),
            "ptx": extract_mma_ptx(gk),
        }

        # Also log-3 1024 x 8192
        U, _ = torch.linalg.qr(torch.randn(1024, 1024, generator=g, dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn(8192, 1024, generator=g, dtype=torch.float64))
        s = torch.logspace(0, -3, 1024, dtype=torch.float64)
        Xl = (U * s[None, :]) @ V.T
        Xldt = Xl.to(dev, dtype=dt).contiguous()
        refl = (Xldt.double() ** 2).sum(dim=1)
        out_l = torch.empty((1024,), device=dev, dtype=torch.float32)
        gdiag64[(16,)](Xldt, out_l, 8192, BK=BK, USE_TF32=use_tf32)
        diffl = out_l.double() - refl
        r["fp_gram_bias"]["log3_1024x8192"] = {
            "mean_bias": float(diffl.mean().item()),
            "std_bias": float(diffl.std().item()),
            "diag_mean": float(refl.mean().item()),
            "rel_pct": round(100.0 * abs(float(diffl.mean().item())) / float(refl.mean().item()), 6),
        }

        print(f"=== {name} (BK={BK}, tf32={use_tf32}) PTX={r['ptx']} ===", flush=True)
        print("  pos[13,14,15,22,23,24,25]:", {k: r["single_bit_pos"][k] for k in ["13","14","15","22","23","24","25"] if k in r["single_bit_pos"]})
        print("  sum_terms ratios:", {k: v["ratio"] for k, v in r["sum_terms"].items() if int(k) in (12,13,14,15,16,17,18,22,23,24,25,26)})
        print("  kloop_bias:", r["kloop_bias"])
        print("  gauss_256x8192:", r["fp_gram_bias"]["gauss_256x8192"])
        print("  log3_1024x8192:", r["fp_gram_bias"]["log3_1024x8192"], flush=True)
        return r

    # Also test exact FP8 BK=128 / torch._scaled_mm if available!
    out = {"gpu": gname, "cc": list(cc), "probes": {}}
    out["probes"]["FP16_BK32"] = probe_m64(torch.float16, "FP16", BK=32)
    out["probes"]["BF16_BK32"] = probe_m64(torch.bfloat16, "BF16", BK=32)
    out["probes"]["TF32_BK32"] = probe_m64(torch.float32, "TF32", BK=32, use_tf32=True)
    out["probes"]["FP8_E4M3_BK32"] = probe_m64(torch.float8_e4m3fn, "FP8_E4M3", BK=32)
    out["probes"]["FP8_E5M2_BK32"] = probe_m64(torch.float8_e5m2, "FP8_E5M2", BK=32)
    out["probes"]["FP8_E4M3_BK128"] = probe_m64(torch.float8_e4m3fn, "FP8_E4M3", BK=128)
    return out


@app.function(image=image, gpu="H100", timeout=300)
def run_h100() -> dict:
    return _run_m9()


@app.function(image=image, gpu="B200", timeout=300)
def run_b200() -> dict:
    return _run_m9()


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_b200.remote() if gpu.upper() == "B200" else run_h100.remote()
    out_p = pathlib.Path(f"/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m9_m64_silicon_{gpu.lower()}.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
