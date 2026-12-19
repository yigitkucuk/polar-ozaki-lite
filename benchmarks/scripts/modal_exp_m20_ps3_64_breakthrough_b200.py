"""
EXPERIMENT M20 (B200): IS PS3_64 ([6, 4] = SAME 10 SQUARINGS = SAME 3α+17 FLOPs!) + S=65536
THE NEW, EVEN STRONGER DEFAULT ALGORITHM?!
M19 discovered PS3_64 + S=65536 drops stress max norm from 1.0869 -> 1.0730 (TIGHTER than PS3-55's own 1.0813!)
with ZERO extra FLOPs!
Here we test PS3_64 + S=65536 on:
  1. Full 110-matrix tests/stress_test.py (n=768, 55 wide + 55 tall) in BOTH FP16 and BF16-IO!
  2. Live 100% Native CuTeDSL FineWeb GPT (exact M1/M13/M15 setup!):
     - PS3_64 + S=65536, w=0,  s42 (d=768, d_mlp=6144, 1k steps) -> does ZERO warmup hit 0/720?!
     - PS3_64 + S=65536, w=50, s42 (d=768, d_mlp=6144, 1k steps) -> does pure FP16 hit 0/720?!
     - PS3_64 + S=65536, w=50, s43 (d=768, d_mlp=6144, 1k steps)
     - L_PS3_64 + S=65536, w=50 (d=1024, d_mlp=8192, 600 steps)
     - Also compare PS3_64 + S=1 (w=50, s42) briefly? Skip to stay fast; run stress S=1 instead!
  3. B200 CUDA Graph latency of PS3_64 + S=65536 vs PS3_55 + S=65536 on 4096x16384, 4096x65536, 4096x131072!
"""
import json, pathlib, modal

app = modal.App("oz-m20-ps3-64-b200")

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


@app.function(image=image, gpu="B200", timeout=1800)
def run_m20() -> dict:
    import math, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    import triton, triton.language as tl
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55, PS3_64
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    @triton.jit
    def split_diag_scale_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, S: tl.constexpr, BK: tl.constexpr):
        idx = tl.program_id(0) * BK + tl.arange(0, BK); mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N; col = idx % N
        v = tl.where(row == col, tl.load(Diag_ptr + row, mask=mk, other=0.0), v)
        vh = v.to(tl.float16); vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk); tl.store(Ol_ptr + idx, vl, mask=mk)

    def make_spec(name, n, m, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        U, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn(m, n, generator=g, dtype=torch.float64))
        if name == "lin(0,0.5)": s = torch.linspace(1.0, 0.5, n, dtype=torch.float64)
        elif name == "log(0,-3)": s = torch.logspace(0, -3, n, dtype=torch.float64)
        elif name == "log(0,-5)": s = torch.logspace(0, -5, n, dtype=torch.float64)
        elif name == "log(0,-7)": s = torch.logspace(0, -7, n, dtype=torch.float64)
        elif name == "log(0,-9)": s = torch.logspace(0, -9, n, dtype=torch.float64)
        elif name == "half_log+0":
            s = torch.zeros(n, dtype=torch.float64); s[:n//2] = torch.logspace(0, -3, n//2, dtype=torch.float64)
        elif name == "rank10+0":
            s = torch.zeros(n, dtype=torch.float64); s[:10] = torch.logspace(0, -1, 10, dtype=torch.float64)
        elif name == "rank2+0":
            s = torch.zeros(n, dtype=torch.float64); s[0], s[1] = 1.0, 0.1
        elif name == "2+tail":
            s = torch.zeros(n, dtype=torch.float64); s[0], s[1] = 1.0, 0.1; s[2:] = 1e-6
        elif name == "mix(-10)":
            s = torch.cat([torch.linspace(1.0, 0.5, n//4, dtype=torch.float64), torch.logspace(-1, -10, n - n//4, dtype=torch.float64)])
        elif name == "Gamma(3,0.5)":
            s = torch.distributions.Gamma(3.0, 0.5).sample((n,)).double()
            s, _ = torch.sort(s, descending=True); s = s / s[0]
        return ((U * s[None, :]) @ V.T).to(dev, dtype=torch.float16).contiguous()

    bufs = {}
    def get_bufs(n):
        if n not in bufs:
            bufs[n] = {
                "G32": torch.empty((1, n, n), device=dev, dtype=torch.float32),
                "G0h": torch.empty((1, n, n), device=dev, dtype=torch.float16),
                "G0l": torch.empty((1, n, n), device=dev, dtype=torch.float16),
                "Y": torch.empty((1, n, n), device=dev, dtype=torch.float16),
                "w1": [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)],
                "w2": [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)],
            }
        return bufs[n]

    def ortho_ozl(G2d, circ, S=65536.0, step=100, warmup_k=0, out_bf16=False):
        tall = G2d.size(0) > G2d.size(1)
        X0 = (G2d.mT if tall else G2d).contiguous()
        n, m = X0.shape; bf = get_bufs(n)
        Xf = X0.float(); rs = (Xf * Xf).sum(dim=1)
        inv = 1.0 / (torch.sqrt(rs.sum()) + 1e-7)
        sd = rs * (inv * inv)
        Xn = (Xf * inv).to(torch.float16).contiguous().unsqueeze(0)
        if step <= warmup_k:
            w = bf["w1"]; X = Xn
            for _, steps in PS3_55:
                gemm_symmetric(X, X.mT, out=w[0])
                for dst, src, add, a, b, c in steps:
                    gemm_symmetric_fused_out(w[src], w[src], w[dst], C=w[add], alpha=float(a), beta=float(b), diag=float(c))
                X = gemm(w[steps[-1][0]], X, tuned=False)
            out = X.squeeze(0)
        else:
            G32, G0h, G0l, Y, w1, w2 = bf["G32"], bf["G0h"], bf["G0l"], bf["Y"], bf["w1"], bf["w2"]
            gemm_symmetric(Xn, Xn.mT, out=G32)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=S, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in circ[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[circ[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/S, beta=1.0, out=Y, tuned=False)
            gemm_symmetric(B1, Y, out=w2[0])
            for dst, src, add, a, b, c in circ[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[circ[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            if out_bf16:
                out_t = torch.empty((1, n, m), device=dev, dtype=torch.bfloat16)
                gemm(G0h, Xn, out=out_t, tuned=False)
                out = out_t.squeeze(0)
            else:
                out = gemm(G0h, Xn, tuned=False).squeeze(0)
        return out.mT if tall else out

    # 1. Full 110-matrix stress test (wide+tall, FP16 S=65536, FP16 S=1, BF16-IO S=65536)
    spectra = ["lin(0,0.5)","log(0,-3)","log(0,-5)","log(0,-7)","log(0,-9)","half_log+0","rank10+0","rank2+0","2+tail","mix(-10)","Gamma(3,0.5)"]
    stress = {}
    for label, S, bf16 in [("PS3_64_S1_FP16", 1.0, False), ("PS3_64_S65536_FP16", 65536.0, False), ("PS3_64_S65536_BF16IO", 65536.0, True)]:
        for orient in ("wide", "tall"):
            o3 = o30 = inf = 0; mx = 0.0; worst = ""; mix2s = []
            for sp in spectra:
                for sd_i in range(5):
                    X = make_spec(sp, 768, 3072, sd_i)
                    if orient == "tall": X = X.T.contiguous()
                    out = ortho_ozl(X, PS3_64, S=S, out_bf16=bf16)
                    if not torch.isfinite(out).all(): inf += 1; continue
                    sv = torch.linalg.matrix_norm(out.float(), ord=2).item()
                    if sv > mx: mx = sv; worst = sp
                    if sv > 1.03 * 1.081: o3 += 1
                    if sv > 1.30 * 1.081: o30 += 1
                    P = (out.T @ out).float() if orient == "tall" else (out @ out.T).float()
                    mix2s.append(torch.linalg.matrix_norm(P - P.diagonal().diag(), ord=2).item())
            stress[f"{label}_{orient}"] = {"o3": o3, "o30": o30, "inf": inf, "max": round(mx, 4), "worst": worst, "mix2": round(float(np.mean(mix2s)), 4)}
            print(f"STRESS {label}_{orient:4s}: o3={o3:2d}/55 o30={o30}/55 inf={inf} max={mx:.4f} ({worst}) mix2={stress[f'{label}_{orient}']['mix2']:.4f}", flush=True)

    # 2. CUDA Graph latency PS3_64 vs PS3_55 (S=65536)
    lat = {}
    for n, m in [(4096, 16384), (4096, 65536), (4096, 131072)]:
        Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
        Xn = (Xn / (Xn.float().norm() + 1e-7)).contiguous()
        sd = torch.full((n,), 1.0/n, device=dev, dtype=torch.float32)
        bf = get_bufs(n); out_t = torch.empty((1, n, m), device=dev, dtype=torch.float16)
        def make_fn(circ):
            def fn():
                G32, G0h, G0l, Y, w1, w2 = bf["G32"], bf["G0h"], bf["G0l"], bf["Y"], bf["w1"], bf["w2"]
                gemm_symmetric(Xn, Xn.mT, out=G32)
                split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=65536.0, BK=1024)
                w0_w = False
                for dst, src, add, a, b, c in circ[0][1]:
                    st = G0h if (src == 0 and not w0_w) else w1[src]
                    at = G0h if (add == 0 and not w0_w) else w1[add]
                    gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                    if dst == 0: w0_w = True
                B1 = w1[circ[0][1][-1][0]]
                gemm(G0h, B1, out=G32, tuned=False)
                gemm_add(G0l, B1, C=G32, alpha=1.0/65536.0, beta=1.0, out=Y, tuned=False)
                gemm_symmetric(B1, Y, out=w2[0])
                for dst, src, add, a, b, c in circ[1][1]:
                    gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
                B2 = w2[circ[1][1][-1][0]]
                gemm(B2, B1, out=G0h, tuned=False)
                gemm(G0h, Xn, out=out_t, tuned=False)
            return fn
        def cg(fn):
            for _ in range(8): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(40):
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            return round(float(np.median(ts)), 4)
        t55 = cg(make_fn(PS3_55))
        t64 = cg(make_fn(PS3_64))
        lat[f"{n}x{m}"] = {"PS3_55_ms": t55, "PS3_64_ms": t64}
        print(f"LAT {n}x{m:6d}: PS3_55={t55:.4f}ms  PS3_64={t64:.4f}ms", flush=True)
        del Xn, out_t

    # 3. Live FineWeb GPT (exact M1/M13/M15 model!) with PS3_64 + S=65536 (FP16!)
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

    def train_one(name, seed, d, nh, d_mlp, steps, warmup_k, B):
        torch.manual_seed(seed); torch.cuda.manual_seed(seed)
        model = GPT(d, nh, d_mlp).to(dev)
        mp, ap = [], []
        for pn, p in model.named_parameters():
            if pn.startswith("blocks.") and p.ndim == 2 and any(k in pn for k in (".wo.",".w1.",".w2.")): mp.append(p)
            else: ap.append(p)
        adam = torch.optim.AdamW(ap, lr=3e-4, betas=(0.9,0.95), weight_decay=0.01)
        mb = [torch.zeros_like(p) for p in mp]
        audit_steps = {1,2,5,10,20,25,50,55,100,105,150,200,300,400,500,600,700,800,900,1000}
        o3 = o30 = na = o3p = np_ = 0; mx = mxp = 0.0; mt, ft = [], []
        T = 1024; t0 = time.perf_counter()
        for step in range(1, steps + 1):
            lm = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step-1) / max(1, steps)))
            for pg in adam.param_groups: pg["lr"] = 3e-4 * lm
            st = ((step-1)*B*T) % (len(train_toks) - B*T - 1); ch = train_toks[st:st+B*T+1]
            s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s0.record(); model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(ch[:-1].view(B,T).to(dev), ch[1:].view(B,T).to(dev))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); adam.step()
            m0, m1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); m0.record()
            with torch.no_grad():
                for p, buf in zip(mp, mb):
                    g = p.grad; buf.mul_(0.95).add_(g)
                    o = ortho_ozl(g + 0.95 * buf, PS3_64, S=65536.0, step=step, warmup_k=warmup_k)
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
            m1.record(); s1.record()
            if step >= 20:
                torch.cuda.synchronize(); mt.append(m0.elapsed_time(m1)); ft.append(s0.elapsed_time(s1))
        val = round(eval_val(model), 4)
        res = {"val": val, "o3": o3, "n_aud": na, "o3_post": o3p, "n_post": np_, "o30": o30,
               "max_s": round(mx, 4), "max_post": round(mxp, 4),
               "muon_ms": round(float(np.median(mt)), 3), "full_ms": round(float(np.median(ft)), 3),
               "wall_s": round(time.perf_counter()-t0, 1)}
        print(f"RUN {name:18s}: val={val:.4f} o3={o3:2d}/{na} (post {o3p:2d}/{np_}) o30={o30} max={mx:.4f} muon={res['muon_ms']:.3f} full={res['full_ms']:.3f} ({res['wall_s']}s)", flush=True)
        return res

    runs = {}
    runs["PS3_64_S65_w0_s42"]  = train_one("PS3_64_S65_w0_s42",  42, 768, 12, 6144, 1000, 0,  32)
    runs["PS3_64_S65_w50_s42"] = train_one("PS3_64_S65_w50_s42", 42, 768, 12, 6144, 1000, 50, 32)
    runs["PS3_64_S65_w50_s43"] = train_one("PS3_64_S65_w50_s43", 43, 768, 12, 6144, 1000, 50, 32)
    runs["L_PS3_64_S65_w50"]   = train_one("L_PS3_64_S65_w50",   42, 1024, 16, 8192, 600, 50, 24)
    return {"gpu": torch.cuda.get_device_name(0), "stress": stress, "lat": lat, "runs": runs}


@app.local_entrypoint()
def main():
    res = run_m20.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m20_ps3_64_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
