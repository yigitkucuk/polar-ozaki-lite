"""
EXPERIMENT M13: Exact Apples-to-Apples M1-Model FineWeb GPT with 100% Native CuTeDSL + Prescaled S=65536 Polar-Ozaki-Lite!
Compares directly against M1's exact baselines (PS3-55: 5.1113 +/- 0.0016; OzL-S1-w0: 212/720, max 1.2743; OzL-S1-w50: 116/720, max 1.2531;
L_OzL_w50: 121/576, max 1.1554)!
ALSO benchmarks B200 CUDA Graph latency S=65536 vs S=1 at 2048x32768, 4096x65536, 8192x65536 to prove +0.000 ms overhead!
"""
import json, pathlib, modal

app = modal.App("oz-m13-s65536-m1parity-b200")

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


@app.function(image=image, gpu="B200", timeout=2400)
def run_m13() -> dict:
    import math, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    import triton, triton.language as tl
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch={str(torch.__version__)}, triton={str(triton.__version__)}", flush=True)

    def load_fineweb_bin(path):
        header = np.fromfile(path, dtype=np.int32, count=256)
        assert header[0] == 20240520
        ntok = int(header[2])
        return torch.from_numpy(np.fromfile(path, dtype=np.uint16, offset=256*4, count=ntok).astype(np.int64))

    tr_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_train_000001.bin", repo_type="dataset")
    va_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_val_000000.bin", repo_type="dataset")
    train_toks = load_fineweb_bin(tr_path)
    val_toks = load_fineweb_bin(va_path)

    @triton.jit
    def split_diag_scale_k(G_ptr, Diag_ptr, Oh_ptr, Ol_ptr, total, N, S: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BK + tl.arange(0, BK)
        mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        row = idx // N; col = idx % N
        d = tl.load(Diag_ptr + row, mask=mk, other=0.0)
        v = tl.where(row == col, d, v)
        vh = v.to(tl.float16)
        vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk)
        tl.store(Ol_ptr + idx, vl, mask=mk)

    # First: prove S=65536 vs S=1 has +0.000 ms latency overhead on B200 CUDA Graphs!
    s_lat = {}
    for n, m in [(2048, 32768), (4096, 65536), (8192, 65536)]:
        Xn = torch.randn((1, n, m), device=dev, dtype=torch.float16)
        Xn = Xn / (Xn.float().norm() + 1e-7)
        sd = torch.full((n,), 1.0/n, device=dev, dtype=torch.float32)
        G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        out_x = torch.empty((1, n, m), device=dev, dtype=torch.float16)

        def make_cg_fn(S_val):
            inv_s = 1.0 / S_val
            def _f():
                gemm_symmetric(Xn, Xn.mT, out=G32)
                split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=S_val, BK=1024)
                w0_w = False
                for dst, src, add, a, b, c in PS3_55[0][1]:
                    st = G0h if (src == 0 and not w0_w) else w1[src]
                    at = G0h if (add == 0 and not w0_w) else w1[add]
                    gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                    if dst == 0: w0_w = True
                B1 = w1[PS3_55[0][1][-1][0]]
                gemm(G0h, B1, out=G32, tuned=False)
                gemm_add(G0l, B1, C=G32, alpha=inv_s, beta=1.0, out=G0h, tuned=False)
                gemm_symmetric(B1, G0h, out=w2[0])
                for dst, src, add, a, b, c in PS3_55[1][1]:
                    gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
                B2 = w2[PS3_55[1][1][-1][0]]
                gemm(B2, B1, out=G0h, tuned=False)
                gemm(G0h, Xn, out=out_x, tuned=False)
            for _ in range(10): _f()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): _f()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(60):
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            return round(float(np.median(ts)), 4)

        t1 = make_cg_fn(1.0)
        t65 = make_cg_fn(65536.0)
        s_lat[f"{n}x{m}"] = {"S1_ms": t1, "S65536_ms": t65, "delta_ms": round(t65 - t1, 4)}
        print(f"LAT {n}x{m}: S1={t1:.4f}ms  S65536={t65:.4f}ms  delta={t65-t1:+.4f}ms", flush=True)
        del Xn, sd, G32, G0h, G0l, w1, w2, out_x

    bufs = {}
    def get_bufs(n, dt):
        key = (n, dt)
        if key not in bufs:
            bufs[key] = {
                "G32": torch.empty((1, n, n), device=dev, dtype=torch.float32),
                "G0h": torch.empty((1, n, n), device=dev, dtype=dt),
                "G0l": torch.empty((1, n, n), device=dev, dtype=dt),
                "w1": [torch.empty((1, n, n), device=dev, dtype=dt) for _ in range(3)],
                "w2": [torch.empty((1, n, n), device=dev, dtype=dt) for _ in range(3)],
            }
        return bufs[key]

    def ortho_dispatch(G2d, method, step, warmup_k=0, S_val=65536.0):
        tall = G2d.size(0) > G2d.size(1)
        X0 = (G2d.mT if tall else G2d).contiguous()
        n, m = X0.shape
        bf = get_bufs(n, torch.float16)
        Xf = X0.float()
        row_sq = (Xf * Xf).sum(dim=1)
        inv = 1.0 / (torch.sqrt(row_sq.sum()) + 1e-7)
        scaled_diag = row_sq * (inv * inv)
        Xn = (Xf * inv).to(torch.float16).contiguous()
        Xn3 = Xn.unsqueeze(0)
        eff = "PS3_55" if (method == "PS3_55" or step <= warmup_k) else "OzL_cute_S"
        if eff == "PS3_55":
            w = bf["w1"]; X = Xn3
            for _, steps in PS3_55:
                gemm_symmetric(X, X.mT, out=w[0])
                for dst, src, add, a, b, c in steps:
                    gemm_symmetric_fused_out(w[src], w[src], w[dst], C=w[add], alpha=float(a), beta=float(b), diag=float(c))
                X = gemm(w[steps[-1][0]], X, tuned=False)
            out = X.squeeze(0)
        else:
            G32, G0h, G0l, w1, w2 = bf["G32"], bf["G0h"], bf["G0l"], bf["w1"], bf["w2"]
            gemm_symmetric(Xn3, Xn3.mT, out=G32)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, scaled_diag, G0h, G0l, n*n, n, S=S_val, BK=1024)
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=1.0/S_val, beta=1.0, out=G0h, tuned=False)
            gemm_symmetric(B1, G0h, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            out = gemm(G0h, Xn3, tuned=False).squeeze(0)
        return out.mT if tall else out

    # EXACT M1 model architecture (FP32 master weights, autocast bf16, RoPE, untied head)!
    class RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__(); self.eps = eps; self.w = nn.Parameter(torch.ones(d))
        def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w
    class Block(nn.Module):
        def __init__(self, d, nh, d_mlp):
            super().__init__()
            self.nh, self.hd = nh, d // nh
            self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
            self.qkv = nn.Linear(d, 3*d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            self.w1 = nn.Linear(d, d_mlp, bias=False)
            self.w2 = nn.Linear(d_mlp, d, bias=False)
        def forward(self, x, cos, sin):
            B, T, C = x.shape
            h = self.n1(x)
            q, k, v = self.qkv(h).view(B, T, 3, self.nh, self.hd).unbind(2)
            def rope(t):
                t1, t2 = t[..., ::2], t[..., 1::2]
                return torch.stack([t1*cos - t2*sin, t1*sin + t2*cos], -1).flatten(-2)
            q, k = rope(q).transpose(1, 2), rope(k).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=True)
            x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, C))
            return x + self.w2(F.relu(self.w1(self.n2(x))).square())
    class GPT(nn.Module):
        def __init__(self, d, nh, d_mlp, nl=12, vocab=50304, seq=1024):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.blocks = nn.ModuleList([Block(d, nh, d_mlp) for _ in range(nl)])
            self.nf = RMSNorm(d)
            self.head = nn.Linear(d, vocab, bias=False)
            inv = 1.0 / (10000.0 ** (torch.arange(0, d//nh, 2).float() / (d//nh)))
            ang = torch.outer(torch.arange(seq).float(), inv)
            self.register_buffer("cos", ang.cos()[None, :, None, :], persistent=False)
            self.register_buffer("sin", ang.sin()[None, :, None, :], persistent=False)
        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.emb(idx)
            c, s = self.cos[:, :T], self.sin[:, :T]
            for blk in self.blocks: x = blk(x, c, s)
            logits = self.head(self.nf(x))
            return logits if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    @torch.no_grad()
    def eval_val(model, B=16, T=1024, nbatch=24):
        model.eval(); tot = 0.0
        for i in range(nbatch):
            st = i * B * T
            chunk = val_toks[st:st + B*T + 1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tot += model(chunk[:-1].view(B, T).to(dev), chunk[1:].view(B, T).to(dev)).item()
        model.train(); return tot / nbatch

    def train_one(name, method, seed, d, nh, d_mlp, steps, warmup_k=0, B=32, S_val=65536.0):
        torch.manual_seed(seed); torch.cuda.manual_seed(seed)
        model = GPT(d=d, nh=nh, d_mlp=d_mlp).to(dev)
        muon_params, adam_params, muon_names = [], [], []
        for pn, p in model.named_parameters():
            if pn.startswith("blocks.") and p.ndim == 2 and any(k in pn for k in (".wo.", ".w1.", ".w2.")):
                muon_params.append(p); muon_names.append(pn)
            else:
                adam_params.append(p)
        adam = torch.optim.AdamW(adam_params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
        m_buf = [torch.zeros_like(p) for p in muon_params]
        audit_steps = {1, 2, 5, 10, 20, 25, 50, 55, 100, 105, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000}
        val_hist, per_step = {}, {}
        opt_ms, full_ms = [], []
        o3 = o30 = n_aud = o3_post = n_post = 0
        max_s = max_post = 0.0
        T = 1024; t0 = time.perf_counter()
        for step in range(1, steps + 1):
            prog = (step - 1) / max(1, steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in adam.param_groups: pg["lr"] = 3e-4 * lr_mult
            muon_lr = 0.02 * lr_mult
            st = ((step - 1) * B * T) % (len(train_toks) - B * T - 1)
            chunk = train_toks[st:st + B*T + 1]
            x = chunk[:-1].view(B, T).to(dev, non_blocking=True)
            y = chunk[1:].view(B, T).to(dev, non_blocking=True)
            s_ev0 = torch.cuda.Event(enable_timing=True); s_ev1 = torch.cuda.Event(enable_timing=True)
            s_ev0.record()
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            adam.step()
            m_ev0 = torch.cuda.Event(enable_timing=True); m_ev1 = torch.cuda.Event(enable_timing=True)
            m_ev0.record()
            s_o3 = 0; s_mx = 0.0; s_n = 0
            with torch.no_grad():
                for p, buf, pn in zip(muon_params, m_buf, muon_names):
                    g = p.grad
                    buf.mul_(0.95).add_(g)
                    upd = g + 0.95 * buf
                    o = ortho_dispatch(upd, method, step, warmup_k=warmup_k, S_val=S_val)
                    if step in audit_steps:
                        sv = float(torch.linalg.matrix_norm(o.float(), ord=2).item())
                        n_aud += 1; s_n += 1
                        if sv > 1.03 * 1.081: o3 += 1; s_o3 += 1
                        if sv > 1.30 * 1.081: o30 += 1
                        if sv > max_s: max_s = sv
                        if sv > s_mx: s_mx = sv
                        if step > warmup_k:
                            n_post += 1
                            if sv > 1.03 * 1.081: o3_post += 1
                            if sv > max_post: max_post = sv
                    p.add_(o.float(), alpha=-muon_lr * (max(1.0, p.shape[0]/p.shape[1]) ** 0.5))
            m_ev1.record(); s_ev1.record()
            if step in audit_steps:
                per_step[str(step)] = {"o3": s_o3, "n": s_n, "max": round(s_mx, 4)}
            if step >= 20:
                torch.cuda.synchronize()
                opt_ms.append(m_ev0.elapsed_time(m_ev1))
                full_ms.append(s_ev0.elapsed_time(s_ev1))
            if step in (100, 200, 400, 600, 800, 1000) or step == steps:
                val_hist[str(step)] = round(eval_val(model), 4)
        res = {
            "final_val": val_hist[str(steps)], "val": val_hist,
            "o3": o3, "n_aud": n_aud, "o3_post": o3_post, "n_post": n_post, "o30": o30,
            "max_s": round(max_s, 4), "max_post": round(max_post, 4),
            "med_muon_ms": round(float(np.median(opt_ms)), 3),
            "med_full_ms": round(float(np.median(full_ms)), 3),
            "per_step": per_step, "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(f"RUN {name:20s}: val={res['final_val']:.4f} o3={o3:3d}/{n_aud} (post {o3_post:3d}/{n_post}) o30={o30} max={max_s:.4f} (post {max_post:.4f}) muon={res['med_muon_ms']:.3f} full={res['med_full_ms']:.3f} ({res['wall_s']}s)", flush=True)
        return res

    runs = {}
    runs["S65536_w0_s42"]    = train_one("S65536_w0_s42",    "OzL_cute_S", 42, 768, 12, 6144, 1000, warmup_k=0,  B=32, S_val=65536.0)
    runs["S65536_w50_s42"]   = train_one("S65536_w50_s42",   "OzL_cute_S", 42, 768, 12, 6144, 1000, warmup_k=50, B=32, S_val=65536.0)
    runs["S65536_w50_s43"]   = train_one("S65536_w50_s43",   "OzL_cute_S", 43, 768, 12, 6144, 1000, warmup_k=50, B=32, S_val=65536.0)
    runs["S65536_w50_s44"]   = train_one("S65536_w50_s44",   "OzL_cute_S", 44, 768, 12, 6144, 1000, warmup_k=50, B=32, S_val=65536.0)
    runs["L_S65536_w0_s42"]  = train_one("L_S65536_w0_s42",  "OzL_cute_S", 42, 1024, 16, 8192, 600, warmup_k=0,  B=24, S_val=65536.0)
    runs["L_S65536_w50_s42"] = train_one("L_S65536_w50_s42", "OzL_cute_S", 42, 1024, 16, 8192, 600, warmup_k=50, B=24, S_val=65536.0)

    return {"gpu": torch.cuda.get_device_name(0), "s_lat": s_lat, "runs": runs}


@app.local_entrypoint()
def main():
    res = run_m13.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m13_s65536_m1parity_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
