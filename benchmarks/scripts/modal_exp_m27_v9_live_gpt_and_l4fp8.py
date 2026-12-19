"""
EXPERIMENT M27 (v9):
1. Hardware B200 CUDA Graph benchmark of Line 4 (Y = G0h@B1 + S^-1 * G0l_fp8@B1_fp8, 3α+16!)
   using real torch._scaled_mm per-tensor E4M3 vs FP16 quack.gemm+gemm_add & Triton oz2_s65536_k
   at n = 4096, 8192, 12288, 16384!
2. Live FineWeb 12-layer GPT pretraining (exact M1/M13/M15 setup: d=768, d_mlp=6144, α=8, s42, w=50, 1000 steps)
   comparing against PS3-55 (5.1124), OzL S=65536 (5.1131, 2/720), BF16L (5.1123, 1/720):
   - L4_FP8_w50:     3α+16 (per-tensor E4M3 for G0_l @ B1; 0/33 max 1.0862 on stress!)
   - OzL_225a_w50:   2.25α (g0_2s_row + mx_2s_row; 0/27 >3% on all non-rank2 spectra!)
   - OzL_2a_M1X2_w50: 2.0α (FP16 G0 + M_1s @ X_2s rowM/colX E4M3)
   - OzL_15a_MX1_w50: 1.5α FP16-equiv MX (FP16 G0 + M_1s @ X_1s rowM/colX E4M3; 4.65 ms = 7.36x PE!)
   - OzL_FULL_FP8_w50: full 1.5α FP8 (G0_1s_row E4M3 + M_1s @ X_1s rowM/colX E4M3; 3.63 ms = 9.44x PE!)
"""
import json, pathlib, modal

app = modal.App("oz-m27-v9-live-gpt-b200")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.14.0", "numpy", "triton", "huggingface_hub", extra_index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("quack-kernels==0.6.5", "nvidia-cutlass-dsl==4.8.0", extra_options="--no-build-isolation")
    .run_commands(
        "python -m pip install --no-deps triton==3.9.0",
        "git clone --depth 1 https://github.com/zhehangdu/polar-switch.git /opt/polar-switch",
        "cd /opt/polar-switch && python -m pip install --no-deps -e .",
    )
)


@app.function(image=image, gpu="B200", timeout=1500)
def run_m27() -> dict:
    import math, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    import triton, triton.language as tl
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # ===== PART 1: LINE 4 (Y) FP8 vs FP16 HARDWARE CUDA GRAPH BENCHMARK =====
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

    @triton.jit
    def oz2_s65536_k(Ah_ptr, Al_ptr, B_ptr, Out_ptr, N, sm, sk, INV_S,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
        pid = tl.program_id(0)
        np_m, np_n = tl.cdiv(N, BM), tl.cdiv(N, BN)
        np_g = GM * np_n; gid = pid // np_g; first_m = gid * GM
        gm_sz = min(np_m - first_m, GM)
        pm = first_m + ((pid % np_g) % gm_sz); pn = (pid % np_g) // gm_sz
        om = pm * BM + tl.arange(0, BM); on = pn * BN + tl.arange(0, BN)
        ah_acc = tl.zeros((BM, BN), dtype=tl.float32)
        al_acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, N, BK):
            ok = k + tl.arange(0, BK)
            ah = tl.load(Ah_ptr + om[:, None]*sm + ok[None, :]*sk)
            al = tl.load(Al_ptr + om[:, None]*sm + ok[None, :]*sk)
            b  = tl.load(B_ptr  + ok[:, None]*sm + on[None, :]*sk)
            ah_acc = tl.dot(ah, b, ah_acc)
            al_acc = tl.dot(al, b, al_acc)
        tl.store(Out_ptr + om[:, None]*sm + on[None, :]*sk, (ah_acc + al_acc * INV_S).to(tl.float16))

    l4_lat = {}
    for n in (4096, 8192, 12288, 16384):
        G0h = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        B1 = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        Y16 = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        sc = torch.tensor(1.0 / 65536.0, device=dev, dtype=torch.float32)
        sc1 = torch.tensor(1.0, device=dev, dtype=torch.float32)

        def y_cute_fp16():
            gemm(G0h, B1, out=Y32, tuned=False)
            gemm_add(G0l, B1, C=Y32, alpha=1.0/65536.0, beta=1.0, out=Y16, tuned=False)

        def y_cute_fp8_live():
            gemm(G0h, B1, out=Y32, tuned=False)
            gl_q = G0l[0].to(torch.float8_e4m3fn)
            b1_q = B1[0].to(torch.float8_e4m3fn).T.contiguous().T
            y_l = torch._scaled_mm(gl_q, b1_q, scale_a=sc, scale_b=sc1, out_dtype=torch.float16)
            Y16[0].copy_(Y32[0].to(torch.float16) + y_l)

        # Fairer: fused scale_a with pre-scaled B1_q, separate quant (check upper bound too!)
        gl_q_pre = G0l[0].to(torch.float8_e4m3fn)
        b1_q_pre = B1[0].to(torch.float8_e4m3fn).T.contiguous().T
        def y_cute_fp8_preq():
            gemm(G0h, B1, out=Y32, tuned=False)
            y_l = torch._scaled_mm(gl_q_pre, b1_q_pre, scale_a=sc, scale_b=sc1, out_dtype=torch.float16)
            Y16[0].copy_(Y32[0]); Y16[0].add_(y_l)

        # Pure single-GEMM comparison: G0l@B1 in FP16 vs FP8 (live quant vs preq)
        g16_only = bench_cg(lambda: gemm(G0l, B1, out=Y16, tuned=False))
        g8_preq_only = bench_cg(lambda: torch._scaled_mm(gl_q_pre, b1_q_pre, scale_a=sc, scale_b=sc1, out_dtype=torch.float16))
        t_c16 = bench_cg(y_cute_fp16)
        t_c8_live = bench_cg(y_cute_fp8_live)
        t_c8_pre = bench_cg(y_cute_fp8_preq)
        t_tri = None
        if n <= 8192:
            nt = (n // 128) * (n // 128)
            t_tri = bench_cg(lambda: oz2_s65536_k[(nt,)](G0h[0], G0l[0], B1[0], Y16[0], n, n, 1, 1.0/65536.0, BM=128, BN=128, BK=64, GM=8, num_warps=8, num_stages=3))
        l4_lat[str(n)] = {
            "cute_fp16_ms": t_c16, "triton_fp16_ms": t_tri,
            "cute_fp8_live_ms": t_c8_live, "cute_fp8_preq_ms": t_c8_pre,
            "single_fp16_ms": g16_only, "single_fp8_preq_ms": g8_preq_only,
            "x_y_preq_vs_cute16": round(t_c16 / t_c8_pre, 2),
            "x_single_fp8": round(g16_only / g8_preq_only, 2),
        }
        print(f"L4 n={n:5d}: cute16={t_c16:.4f} tri16={t_tri} fp8_live={t_c8_live:.4f} fp8_preq={t_c8_pre:.4f} ({t_c16/t_c8_pre:.2f}x) | 1GEMM: {g16_only:.4f} vs {g8_preq_only:.4f} ({g16_only/g8_preq_only:.2f}x)", flush=True)

    # ===== PART 2: LIVE FINEWEB GPT (exact M1/M13/M15 model!) =====
    def split_fp8(t, n_slices, axis=None, dtype=torch.float8_e4m3fn):
        fmax = 448.0 if dtype == torch.float8_e4m3fn else 57344.0
        rem = t.float()
        slices = []
        for _ in range(n_slices):
            amax = rem.abs().amax().clamp_min(1e-30) if axis is None else rem.abs().amax(dim=axis, keepdim=True).clamp_min(1e-30)
            s = amax / fmax
            q = (rem / s).clamp(-fmax, fmax).to(dtype)
            dq = q.float() * s
            slices.append(dq)
            rem = rem - dq
        return slices

    bufs = {}
    def get_bufs(n):
        if n not in bufs:
            bufs[n] = {
                "G32": torch.empty((1, n, n), device=dev, dtype=torch.float32),
                "G0h": torch.empty((1, n, n), device=dev, dtype=torch.float16),
                "G0l": torch.empty((1, n, n), device=dev, dtype=torch.float16),
                "Y32": torch.empty((1, n, n), device=dev, dtype=torch.float32),
                "Y": torch.empty((1, n, n), device=dev, dtype=torch.float16),
                "w1": [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)],
                "w2": [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)],
            }
        return bufs[n]

    def ortho_mode(G2d, mode, step=100, warmup_k=50):
        tall = G2d.size(0) > G2d.size(1)
        X0 = (G2d.mT if tall else G2d).contiguous()
        n, m = X0.shape; bf = get_bufs(n)
        Xf = X0.float(); rs = (Xf * Xf).sum(dim=1)
        inv = 1.0 / (torch.sqrt(rs.sum()) + 1e-7)
        sd = rs * (inv * inv)
        Xn = (Xf * inv).to(torch.float16).contiguous(); Xn3 = Xn.unsqueeze(0)

        if step <= warmup_k:
            w = bf["w1"]; X = Xn3
            for _, steps in PS3_55:
                gemm_symmetric(X, X.mT, out=w[0])
                for dst, src, add, a, b, c in steps:
                    gemm_symmetric_fused_out(w[src], w[src], w[dst], C=w[add], alpha=float(a), beta=float(b), diag=float(c))
                X = gemm(w[steps[-1][0]], X, tuned=False)
            out = X.squeeze(0)
            return out.mT if tall else out

        S = 65536.0
        G32, G0h, G0l, Y32, Y, w1, w2 = bf["G32"], bf["G0h"], bf["G0l"], bf["Y32"], bf["Y"], bf["w1"], bf["w2"]
        if mode == "ozl_225a":
            xs = split_fp8(Xn, 2, axis=1)
            g = xs[0] @ xs[0].T + xs[0] @ xs[1].T + xs[1] @ xs[0].T
            g.diagonal().copy_(sd)
            G32[0].copy_(g)
        elif mode == "ozl_full_fp8":
            xs = split_fp8(Xn, 1, axis=1)
            g = xs[0] @ xs[0].T
            g.diagonal().copy_(sd)
            G32[0].copy_(g)
        else:
            gemm_symmetric(Xn3, Xn3.mT, out=G32)
            G32[0].diagonal().copy_(sd)

        G0h.copy_(G32)
        G0l.copy_((G32 - G0h.float()) * S)
        w0_w = False
        for dst, src, add, a, b, c in PS3_55[0][1]:
            st = G0h if (src == 0 and not w0_w) else w1[src]
            at = G0h if (add == 0 and not w0_w) else w1[add]
            gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
            if dst == 0: w0_w = True
        B1 = w1[PS3_55[0][1][-1][0]]

        if mode == "l4_fp8":
            gemm(G0h, B1, out=Y32, tuned=False)
            gl = split_fp8(G0l[0], 1, axis=None)[0]
            b1 = split_fp8(B1[0], 1, axis=None)[0]
            Y[0].copy_(Y32[0] + (gl @ b1) * (1.0 / S))
        else:
            gemm(G0h, B1, out=Y32, tuned=False)
            gemm_add(G0l, B1, C=Y32, alpha=1.0/S, beta=1.0, out=Y, tuned=False)

        gemm_symmetric(B1, Y, out=w2[0])
        for dst, src, add, a, b, c in PS3_55[1][1]:
            gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
        B2 = w2[PS3_55[1][1][-1][0]]
        M = gemm(B2, B1, out=G0h, tuned=False)[0]

        if mode == "l4_fp8":
            out = gemm(G0h, Xn3, tuned=False).squeeze(0)
        elif mode == "ozl_225a":
            ms = split_fp8(M, 2, axis=1); xs = split_fp8(Xn, 2, axis=1)
            out = (ms[0] @ xs[0] + ms[0] @ xs[1] + ms[1] @ xs[0]).to(torch.float16)
        elif mode == "ozl_2a_m1x2":
            ms = split_fp8(M, 1, axis=1); xs = split_fp8(Xn, 2, axis=0)
            out = (ms[0] @ xs[0] + ms[0] @ xs[1]).to(torch.float16)
        elif mode in ("ozl_15a_mx1", "ozl_full_fp8"):
            ms = split_fp8(M, 1, axis=1); xs = split_fp8(Xn, 1, axis=0)
            out = (ms[0] @ xs[0]).to(torch.float16)
        return out.mT if tall else out

    def load_bin(path):
        h = np.fromfile(path, dtype=np.int32, count=256)
        return torch.from_numpy(np.fromfile(path, dtype=np.uint16, offset=256*4, count=int(h[2])).astype(np.int64))
    train_toks = load_bin(hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_train_000001.bin", repo_type="dataset"))
    val_toks = load_bin(hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_val_000000.bin", repo_type="dataset"))

    class RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6): super().__init__(); self.eps = eps; self.w = nn.Parameter(torch.ones(d))
        def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w
    class Block(nn.Module):
        def __init__(self, d, nh, d_mlp):
            super().__init__()
            self.nh, self.hd = nh, d // nh
            self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
            self.qkv = nn.Linear(d, 3*d, bias=False); self.wo = nn.Linear(d, d, bias=False)
            self.w1 = nn.Linear(d, d_mlp, bias=False); self.w2 = nn.Linear(d_mlp, d, bias=False)
        def forward(self, x, cos, sin):
            B, T, C = x.shape; q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.nh, self.hd).unbind(2)
            def rope(t): t1, t2 = t[..., ::2], t[..., 1::2]; return torch.stack([t1*cos - t2*sin, t1*sin + t2*cos], -1).flatten(-2)
            y = F.scaled_dot_product_attention(rope(q).transpose(1,2), rope(k).transpose(1,2), v.transpose(1,2), is_causal=True)
            x = x + self.wo(y.transpose(1,2).contiguous().view(B, T, C))
            return x + self.w2(F.relu(self.w1(self.n2(x))).square())
    class GPT(nn.Module):
        def __init__(self, d, nh, d_mlp, nl=12, vocab=50304, seq=1024):
            super().__init__()
            self.emb = nn.Embedding(vocab, d); self.blocks = nn.ModuleList([Block(d, nh, d_mlp) for _ in range(nl)])
            self.nf = RMSNorm(d); self.head = nn.Linear(d, vocab, bias=False)
            inv = 1.0 / (10000.0 ** (torch.arange(0, d//nh, 2).float() / (d//nh)))
            ang = torch.outer(torch.arange(seq).float(), inv)
            self.register_buffer("cos", ang.cos()[None, :, None, :], persistent=False)
            self.register_buffer("sin", ang.sin()[None, :, None, :], persistent=False)
        def forward(self, idx, targets=None):
            B, T = idx.shape; x = self.emb(idx); c, s = self.cos[:, :T], self.sin[:, :T]
            for blk in self.blocks: x = blk(x, c, s)
            logits = self.head(self.nf(x))
            return logits if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    @torch.no_grad()
    def eval_val(model, B=16, T=1024, nbatch=24):
        model.eval(); tot = 0.0
        for i in range(nbatch):
            st = i*B*T; ch = val_toks[st:st+B*T+1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tot += model(ch[:-1].view(B,T).to(dev), ch[1:].view(B,T).to(dev)).item()
        model.train(); return tot / nbatch

    def train_one(name, mode, seed=42, d=768, nh=12, d_mlp=6144, steps=1000, warmup_k=50, B=32):
        torch.manual_seed(seed); torch.cuda.manual_seed(seed)
        model = GPT(d, nh, d_mlp).to(dev)
        mp, ap = [], []
        for pn, p in model.named_parameters():
            if pn.startswith("blocks.") and p.ndim == 2 and any(k in pn for k in (".wo.",".w1.",".w2.")): mp.append(p)
            else: ap.append(p)
        adam = torch.optim.AdamW(ap, lr=3e-4, betas=(0.9,0.95), weight_decay=0.01)
        mb = [torch.zeros_like(p) for p in mp]
        audit_steps = {1,2,5,10,20,25,50,55,100,105,150,200,300,400,500,600,700,800,900,1000}
        o3 = o30 = na = o3p = np_ = 0; mx = mxp = 0.0; diverged = False; fail_step = None
        T = 1024; t0 = time.perf_counter()
        for step in range(1, steps + 1):
            lm = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step-1) / max(1, steps)))
            for pg in adam.param_groups: pg["lr"] = 3e-4 * lm
            st = ((step-1)*B*T) % (len(train_toks) - B*T - 1); ch = train_toks[st:st+B*T+1]
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(ch[:-1].view(B,T).to(dev), ch[1:].view(B,T).to(dev))
            if not torch.isfinite(loss):
                diverged = True; fail_step = step; break
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); adam.step()
            with torch.no_grad():
                for p, buf in zip(mp, mb):
                    g = p.grad; buf.mul_(0.95).add_(g)
                    o = ortho_mode(g + 0.95 * buf, mode, step=step, warmup_k=warmup_k)
                    if not torch.isfinite(o).all():
                        diverged = True; fail_step = step; break
                    if step in audit_steps:
                        sv = float(torch.linalg.matrix_norm(o.float(), ord=2).item())
                        na += 1
                        if sv > 1.03*1.081: o3 += 1
                        if sv > 1.30*1.081: o30 += 1
                        if sv > mx: mx = sv
                        if step > warmup_k:
                            np_ += 1
                            if sv > 1.03*1.081: o3p += 1
                            if sv > mxp: mxp = sv
                    p.add_(o.float(), alpha=-0.02 * lm * (max(1.0, p.shape[0]/p.shape[1]) ** 0.5))
            if diverged: break
        val = None if diverged else round(eval_val(model), 4)
        res = {"mode": mode, "val": val, "diverged": diverged, "fail_step": fail_step,
               "o3": o3, "n_aud": na, "o3_post": o3p, "n_post": np_, "o30": o30,
               "max_s": round(mx, 4), "max_post": round(mxp, 4),
               "wall_s": round(time.perf_counter()-t0, 1)}
        print(f"RUN {name:18s}: val={val} div={diverged} o3={o3}/{na} (post {o3p}/{np_}) o30={o30} max={mx:.4f} ({res['wall_s']}s)", flush=True)
        return res

    runs = {}
    for name, mode in [
        ("L4_FP8_w50",       "l4_fp8"),
        ("OzL_225a_w50",     "ozl_225a"),
        ("OzL_2a_M1X2_w50",  "ozl_2a_m1x2"),
        ("OzL_15a_MX1_w50",  "ozl_15a_mx1"),
        ("OzL_FULL_FP8_w50", "ozl_full_fp8"),
    ]:
        runs[name] = train_one(name, mode)

    return {"gpu": torch.cuda.get_device_name(0), "l4_lat": l4_lat, "runs": runs}


@app.local_entrypoint()
def main():
    res = run_m27.remote()
    out_p = pathlib.Path(__file__).parent / "modal_results" / "exp_m27_v9_live_gpt_b200.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p}")
