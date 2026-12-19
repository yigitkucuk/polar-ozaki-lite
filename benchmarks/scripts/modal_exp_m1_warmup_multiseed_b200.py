"""
EXPERIMENT M1: Close the Early Rank-1 Overshoot + Multi-Seed + Larger-GPT + E2E Step-Time Gaps!
Runs on NVIDIA B200 (quack-kernels==0.6.5, triton==3.9.0, torch==2.14.0+cu130).

Part A (seed 42, 1000 steps, 12L GPT d=768, d_mlp=6144, alpha=8):
  - OzLite_dfix         (diag_fix only, no warmup)
  - OzLite_dfix_w20     (T=2 PS3-55 warmup steps 1..20, then OzLite+diag_fix)
  - OzLite_dfix_w50     (T=2 PS3-55 warmup steps 1..50, then OzLite+diag_fix)
  - OzLite_dfix_w100    (T=2 PS3-55 warmup steps 1..100, then OzLite+diag_fix)
  Logs PER-STEP >3% counts, max spectral norm, val loss curve, median Muon ms, AND full step ms!

Part B (multi-seed parity: seeds 43 & 44, 1000 steps each, d=768, d_mlp=6144, alpha=8):
  - PS3_55 vs OzLite_dfix_w50 (combined with seed 42 => 3-seed mean +/- std!)

Part C (larger model scale + real E2E step share: 12L GPT d=1024, d_mlp=8192, alpha=8, 600 steps, seed 42):
  - PS3_55 vs FIX1-GNS vs OzLite_dfix_w50
  Logs val loss, median Muon ms, AND median FULL training step ms (fwd+bwd+AdamW+Muon)!
"""
import json, pathlib, modal

app = modal.App("oz-m1-warmup-scale-b200")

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


@app.function(image=image, gpu="B200", timeout=2700)
def run_m1() -> dict:
    import math, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    import triton, triton.language as tl
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gram_newton_schulz import GNS_COEFFICIENTS
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch={torch.__version__}, triton={triton.__version__}", flush=True)

    def load_fineweb_bin(path):
        header = np.fromfile(path, dtype=np.int32, count=256)
        assert header[0] == 20240520, f"bad magic {header[0]}"
        ntok = int(header[2])
        tokens = np.fromfile(path, dtype=np.uint16, offset=256*4, count=ntok)
        return torch.from_numpy(tokens.astype(np.int64))

    tr_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_train_000001.bin", repo_type="dataset")
    va_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_val_000000.bin", repo_type="dataset")
    train_toks = load_fineweb_bin(tr_path)
    val_toks = load_fineweb_bin(va_path)

    @triton.jit
    def tri_coord(pid):
        m_est = tl.math.floor((tl.math.sqrt(8.0 * pid.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
        tri = m_est * (m_est + 1) // 2
        if tri > pid: m_est -= 1; tri = m_est * (m_est + 1) // 2
        elif (m_est + 1) * (m_est + 2) // 2 <= pid: m_est += 1; tri = m_est * (m_est + 1) // 2
        return m_est, pid - tri

    @triton.jit
    def gram_split_diag_k(X_ptr, Diag_ptr, Outh_ptr, Outl_ptr, N, K, sxm, sxk, som, sok,
                          FIX_DIAG: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        pm, pn = tri_coord(tl.program_id(0))
        om = pm * BM + tl.arange(0, BM)
        on = pn * BM + tl.arange(0, BM)
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        for k in range(0, K, BK):
            ok = k + tl.arange(0, BK)
            a = tl.load(X_ptr + om[:, None]*sxm + ok[None, :]*sxk)
            b = tl.load(X_ptr + on[None, :]*sxm + ok[:, None]*sxk)
            acc = tl.dot(a, b, acc)
        if FIX_DIAG and pm == pn:
            d_vec = tl.load(Diag_ptr + om)
            acc = tl.where(om[:, None] == on[None, :], d_vec[:, None], acc)
        oh = acc.to(tl.float16)
        ol = (acc - oh.to(tl.float32)).to(tl.float16)
        tl.store(Outh_ptr + om[:, None]*som + on[None, :]*sok, oh)
        tl.store(Outl_ptr + om[:, None]*som + on[None, :]*sok, ol)
        if pm != pn:
            tl.store(Outh_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(oh))
            tl.store(Outl_ptr + on[:, None]*som + om[None, :]*sok, tl.trans(ol))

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

    bufs = {}
    def get_bufs(n, dt):
        key = (n, dt)
        if key not in bufs:
            bufs[key] = {
                "I": torch.eye(n, device=dev, dtype=dt).unsqueeze(0).contiguous(),
                "G0h": torch.empty((n, n), device=dev, dtype=dt),
                "G0l": torch.empty((n, n), device=dev, dtype=dt),
                "Y": torch.empty((n, n), device=dev, dtype=dt),
                "w1": [torch.empty((1, n, n), device=dev, dtype=dt) for _ in range(3)],
                "w2": [torch.empty((1, n, n), device=dev, dtype=dt) for _ in range(3)],
                "M": torch.empty((n, n), device=dev, dtype=dt),
            }
        return bufs[key]

    def ortho_dispatch(G2d, method, dt, step, warmup_k=0):
        tall = G2d.size(0) > G2d.size(1)
        X0 = (G2d.mT if tall else G2d).contiguous()
        n, m = X0.shape
        bf = get_bufs(n, dt)
        Xf = X0.float()
        row_sq = (Xf * Xf).sum(dim=1)
        inv = 1.0 / (torch.sqrt(row_sq.sum()) + 1e-7)
        scaled_diag = row_sq * (inv * inv)
        Xn = (Xf * inv).to(dt).contiguous()
        Xn3 = Xn.unsqueeze(0)

        eff_method = method
        if method == "OzLite_dfix" and step <= warmup_k:
            eff_method = "PS3_55"

        if eff_method == "FIX1":
            R = gemm_symmetric(Xn3, Xn3.mT)
            Q, X = None, Xn3
            for i, (a, b, c) in enumerate(GNS_COEFFICIENTS):
                if i == 2:
                    X = gemm(Q, X, tuned=False)
                    R = gemm_symmetric(X, X.mT)
                    Q = None
                Z = gemm_symmetric(R, R, C=R, alpha=c, beta=b)
                if i == 0 or i == 2:
                    Q = (Z + a * bf["I"]).to(dt)
                else:
                    Q = gemm_add(Q, Z, C=Q, beta=a, tuned=False) if tall else gemm_add(Z, Q, C=Q, beta=a, tuned=False)
                if i in (0, 2, 3):
                    RZ = gemm_symmetric(R, Z, C=R, beta=a)
                    R = gemm_symmetric(Z, RZ, C=RZ, beta=a)
            out = gemm(Q, X, tuned=False).squeeze(0)
        elif eff_method == "PS3_55":
            w = bf["w1"]
            X = Xn3
            for _, steps in PS3_55:
                gemm_symmetric(X, X.mT, out=w[0])
                for dst, src, add, a, b, c in steps:
                    gemm_symmetric_fused_out(w[src], w[src], w[dst], C=w[add], alpha=float(a), beta=float(b), diag=float(c))
                X = gemm(w[steps[-1][0]], X, tuned=False)
            out = X.squeeze(0)
        elif eff_method == "OzLite_dfix":
            G0h, G0l, Y, w1, w2, Mb = bf["G0h"], bf["G0l"], bf["Y"], bf["w1"], bf["w2"], bf["M"]
            nt = n // 128
            bk = 64 if m % 128 != 0 else 128
            gram_split_diag_k[(nt*(nt+1)//2,)](Xn, scaled_diag, G0h, G0l, n, m, m, 1, n, 1, FIX_DIAG=True, BM=128, BK=bk, num_warps=8, num_stages=3)
            w0_written = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                s_t = G0h.unsqueeze(0) if (src == 0 and not w0_written) else w1[src]
                a_t = G0h.unsqueeze(0) if (add == 0 and not w0_written) else w1[add]
                gemm_symmetric_fused_out(s_t, s_t, w1[dst], C=a_t, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_written = True
            B1 = w1[PS3_55[0][1][-1][0]]
            oz2_mm_k[(nt*nt,)](G0h, G0l, B1.squeeze(0), Y, n, n, 1, BM=128, BN=128, BK=64, GM=8, num_warps=8, num_stages=3)
            gemm_symmetric(B1, Y.unsqueeze(0), out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            torch.mm(B2.squeeze(0), B1.squeeze(0), out=Mb)
            out = torch.mm(Mb, Xn)
        return out.mT if tall else out

    class RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.w = nn.Parameter(torch.ones(d))
        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w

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
            v = v.transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, C))
            h2 = self.n2(x)
            x = x + self.w2(F.relu(self.w1(h2)).square())
            return x

    class GPT(nn.Module):
        def __init__(self, d, nh, d_mlp, nl=12, vocab=50304, seq=1024):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.blocks = nn.ModuleList([Block(d, nh, d_mlp) for _ in range(nl)])
            self.nf = RMSNorm(d)
            self.head = nn.Linear(d, vocab, bias=False)
            inv = 1.0 / (10000.0 ** (torch.arange(0, d//nh, 2).float() / (d//nh)))
            t = torch.arange(seq).float()
            ang = torch.outer(t, inv)
            self.register_buffer("cos", ang.cos()[None, :, None, :], persistent=False)
            self.register_buffer("sin", ang.sin()[None, :, None, :], persistent=False)
        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.emb(idx)
            c, s = self.cos[:, :T], self.sin[:, :T]
            for blk in self.blocks:
                x = blk(x, c, s)
            logits = self.head(self.nf(x))
            if targets is None: return logits
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    @torch.no_grad()
    def eval_val(model, B=16, T=1024, nbatch=24):
        model.eval()
        tot = 0.0
        for i in range(nbatch):
            st = i * B * T
            chunk = val_toks[st:st + B*T + 1]
            x = chunk[:-1].view(B, T).to(dev)
            y = chunk[1:].view(B, T).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tot += model(x, y).item()
        model.train()
        return tot / nbatch

    def train_one(name, method, seed, d, nh, d_mlp, steps, warmup_k=0, B=32):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        model = GPT(d=d, nh=nh, d_mlp=d_mlp).to(dev)
        muon_params, adam_params, muon_names = [], [], []
        for pn, p in model.named_parameters():
            if pn.startswith("blocks.") and p.ndim == 2 and any(k in pn for k in (".wo.", ".w1.", ".w2.")):
                muon_params.append(p); muon_names.append(pn)
            else:
                adam_params.append(p)
        adam = torch.optim.AdamW(adam_params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
        m_buf = [torch.zeros_like(p) for p in muon_params]
        dt = torch.float16
        Ubd = 1.081 if method != "FIX1" else 1.2
        audit_steps = {1, 2, 5, 10, 20, 25, 50, 55, 100, 105, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000}
        val_hist, per_step = {}, {}
        opt_ms, full_ms = [], []
        o3, o30, n_aud, o3_post, n_post = 0, 0, 0, 0, 0
        max_s, max_post = 0.0, 0.0
        T = 1024
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            prog = (step - 1) / max(1, steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in adam.param_groups: pg["lr"] = 3e-4 * lr_mult
            muon_lr = 0.02 * lr_mult

            st = ((step - 1) * B * T) % (len(train_toks) - B * T - 1)
            chunk = train_toks[st:st + B*T + 1]
            x = chunk[:-1].view(B, T).to(dev, non_blocking=True)
            y = chunk[1:].view(B, T).to(dev, non_blocking=True)

            s_ev0 = torch.cuda.Event(enable_timing=True)
            s_ev1 = torch.cuda.Event(enable_timing=True)
            s_ev0.record()
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            adam.step()

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            st_o3, st_max, st_n = 0, 0.0, 0
            with torch.no_grad():
                for idx, (p, mb) in enumerate(zip(muon_params, m_buf)):
                    g = p.grad
                    mb.mul_(0.95).add_(g)
                    u_in = g.add(mb, alpha=0.95)
                    upd = ortho_dispatch(u_in, method, dt, step, warmup_k=warmup_k)
                    if step in audit_steps:
                        sv = float(torch.linalg.norm(upd.float(), ord=2).item())
                        n_aud += 1; st_n += 1
                        if sv > max_s: max_s = sv
                        if sv > st_max: st_max = sv
                        if sv > 1.03 * Ubd: o3 += 1; st_o3 += 1
                        if sv > 1.30 * Ubd: o30 += 1
                        if step > warmup_k:
                            n_post += 1
                            if sv > max_post: max_post = sv
                            if sv > 1.03 * Ubd: o3_post += 1
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(upd.to(p.dtype), alpha=-muon_lr * scale)
            ev1.record()
            s_ev1.record()
            torch.cuda.synchronize()
            if step not in audit_steps and step > max(20, warmup_k + 5):
                opt_ms.append(ev0.elapsed_time(ev1))
                full_ms.append(s_ev0.elapsed_time(s_ev1))
            if step in audit_steps:
                per_step[str(step)] = {"o3": st_o3, "n": st_n, "max": round(st_max, 4)}
            if step in (100, 200, 300, 400, 500, 600, 800, 1000) and step <= steps:
                val_hist[str(step)] = round(eval_val(model), 4)
        rec = {
            "name": name, "method": method, "seed": seed, "d": d, "d_mlp": d_mlp, "steps": steps, "warmup_k": warmup_k,
            "val": val_hist, "final_val": val_hist[str(steps)],
            "o3": o3, "o30": o30, "n_aud": n_aud, "max_s": round(max_s, 4),
            "o3_post": o3_post, "n_post": n_post, "max_post": round(max_post, 4),
            "per_step": per_step,
            "med_muon_ms": round(float(np.median(opt_ms)), 3),
            "med_full_ms": round(float(np.median(full_ms)), 3),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(f"DONE {name}: val={rec['final_val']} muon={rec['med_muon_ms']}ms full={rec['med_full_ms']}ms "
              f"o3={o3}/{n_aud} (post={o3_post}/{n_post}, max={rec['max_s']}, max_post={rec['max_post']}) o30={o30} [{rec['wall_s']}s]", flush=True)
        return rec

    out = {"gpu": torch.cuda.get_device_name(0), "part_a": {}, "part_b": {}, "part_c": {}}

    # Part A: Warmup ablation on d=768, d_mlp=6144, seed 42, 1000 steps
    for nm, wk in [("OzL_dfix_w0", 0), ("OzL_dfix_w20", 20), ("OzL_dfix_w50", 50), ("OzL_dfix_w100", 100)]:
        out["part_a"][nm] = train_one(nm, "OzLite_dfix", 42, 768, 12, 6144, 1000, warmup_k=wk, B=32)

    # Part B: Multi-seed parity (seeds 43 & 44, 1000 steps)
    for sd in (43, 44):
        out["part_b"][f"PS3_s{sd}"] = train_one(f"PS3_s{sd}", "PS3_55", sd, 768, 12, 6144, 1000, warmup_k=0, B=32)
        out["part_b"][f"OzL_w50_s{sd}"] = train_one(f"OzL_w50_s{sd}", "OzLite_dfix", sd, 768, 12, 6144, 1000, warmup_k=50, B=32)

    # Part C: Larger GPT (12L, d=1024, d_mlp=8192, alpha=8, 600 steps, B=24 => 24k tok/step)
    for nm, meth, wk in [("L_FIX1", "FIX1", 0), ("L_PS3", "PS3_55", 0), ("L_OzL_w50", "OzLite_dfix", 50)]:
        out["part_c"][nm] = train_one(nm, meth, 42, 1024, 16, 8192, 600, warmup_k=wk, B=24)

    return out


@app.local_entrypoint()
def main():
    res = run_m1.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m1_warmup_multiseed_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
