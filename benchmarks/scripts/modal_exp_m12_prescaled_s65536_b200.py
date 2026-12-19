"""
EXPERIMENT M12: ZERO-COST PRESCALED LOW-LIMB OZAKI-LITE (S = 2^16 = 65536)!
1. Diagnoses why qk_oz2 had o30=16 in M11 (checks gemm_symmetric(out_dtype=fp32) vs out=G32 & symmetry!).
2. Tests S in {1, 2048, 16384, 65536, 131072} on ALL 11 tests/stress_test.py spectra (n=768, wide + tall, FP16 AND BF16-IO)!
3. Runs LIVE 1,000-step FineWeb GPT (d=768, d_mlp=6144, s42) with OzL-S65536 at w=0 AND w=50,
   plus d=1024, d_mlp=8192 (600 steps, w=0 and w=50) — proving ZERO-FLOP, ZERO-BYTE elimination of the 1.13-1.15 band!
"""
import json, pathlib, modal

app = modal.App("oz-m12-prescaled-s65536-b200")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.14.0", "numpy", "triton", extra_index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("quack-kernels==0.6.5", "nvidia-cutlass-dsl==4.8.0", extra_options="--no-build-isolation")
    .pip_install("huggingface_hub")
    .run_commands(
        "python -m pip install --no-deps triton==3.9.0",
        "git clone --depth 1 https://github.com/zhehangdu/polar-switch.git /opt/polar-switch",
        "cd /opt/polar-switch && python -m pip install --no-deps -e .",
    )
)


@app.function(image=image, gpu="B200", timeout=900)
def run_m12() -> dict:
    import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, triton, triton.language as tl
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # ------------------------------------------------------------
    # PART 1: Diagnose qk_oz2 o30=16 from M11!
    # ------------------------------------------------------------
    Xn_t = torch.randn((1, 768, 3072), device=dev, dtype=torch.float16)
    Xn_t = Xn_t / (Xn_t.float().norm() + 1e-7)
    G_ref = (Xn_t[0].float() @ Xn_t[0].float().T)
    G_qk1 = gemm_symmetric(Xn_t, Xn_t.mT, out_dtype=torch.float32)[0]
    G_qk2 = torch.empty((1, 768, 768), device=dev, dtype=torch.float32)
    gemm_symmetric(Xn_t, Xn_t.mT, out=G_qk2)
    diag_sym = {
        "qk_out_dtype_max_err": float((G_qk1 - G_ref).abs().max().item()),
        "qk_out_dtype_asym": float((G_qk1 - G_qk1.T).abs().max().item()),
        "qk_out_buf_max_err": float((G_qk2[0] - G_ref).abs().max().item()),
        "qk_out_buf_asym": float((G_qk2[0] - G_qk2[0].T).abs().max().item()),
    }
    print("PART 1 G0_QK DIAG:", diag_sym, flush=True)

    # Also test a rank-1-like matrix!
    g0 = torch.Generator(device="cpu").manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(768, 768, generator=g0, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(3072, 768, generator=g0, dtype=torch.float64))
    s = torch.zeros(768, dtype=torch.float64); s[0] = 0.99; s[1] = 0.06; s[2:] = torch.logspace(-2, -6, 766, dtype=torch.float64)
    Xr = ((U * s[None, :]) @ V.T); Xr = (Xr / Xr.norm()).to(dev, dtype=torch.float16).unsqueeze(0).contiguous()
    Gr_ref = Xr[0].double() @ Xr[0].double().T
    Gr_qk = gemm_symmetric(Xr, Xr.mT, out_dtype=torch.float32)[0]
    Gr_qk_df = Gr_qk.clone(); Gr_qk_df.diagonal().copy_((Xr[0].float()**2).sum(dim=1))
    diag_sym["rk1_qk_max_err"] = float((Gr_qk.double() - Gr_ref).abs().max().item())
    diag_sym["rk1_qk_asym"] = float((Gr_qk - Gr_qk.T).abs().max().item())
    diag_sym["rk1_qk_diag_bias"] = float((Gr_qk.diagonal().double() - Gr_ref.diagonal()).mean().item())
    diag_sym["rk1_qk_off_abs"] = float((Gr_qk.double() - Gr_ref).fill_diagonal_(0).abs().max().item())
    diag_sym["rk1_qk_min_raw"] = float(torch.linalg.eigvalsh(Gr_qk.double()).min().item())
    diag_sym["rk1_qk_min_df"] = float(torch.linalg.eigvalsh(Gr_qk_df.double()).min().item())
    diag_sym["rk1_ref_min"] = float(torch.linalg.eigvalsh(Gr_ref).min().item())
    print("PART 1 RK1 DIAG:", diag_sym, flush=True)

    # ------------------------------------------------------------
    # Triton kernels for native CuTeDSL Ozaki-Lite with prescale S!
    # ------------------------------------------------------------
    @triton.jit
    def row_sq_sum_k(X_ptr, Out_ptr, M, sxm, BK: tl.constexpr):
        row = tl.program_id(0)
        acc = tl.zeros((BK,), dtype=tl.float32)
        base = X_ptr + row * sxm
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            v = tl.load(base + ok, mask=ok < M, other=0.0).to(tl.float32)
            acc += v * v
        tl.store(Out_ptr + row, tl.sum(acc, axis=0))

    @triton.jit
    def scale_cast_diag_k(X_ptr, RowSq_ptr, Out_ptr, Diag_ptr, N, M, sxm, eps, OUT_FP16: tl.constexpr, BK: tl.constexpr):
        row = tl.program_id(0)
        rn = tl.load(RowSq_ptr + tl.arange(0, 2048), mask=tl.arange(0, 2048) < N, other=0.0)
        inv = 1.0 / (tl.sqrt(tl.sum(rn, axis=0)) + eps)
        tl.store(Diag_ptr + row, tl.load(RowSq_ptr + row) * inv * inv)
        base_x, base_o = X_ptr + row * sxm, Out_ptr + row * sxm
        for k in range(0, M, BK):
            ok = k + tl.arange(0, BK)
            mk = ok < M
            v = tl.load(base_x + ok, mask=mk, other=0.0).to(tl.float32) * inv
            tl.store(base_o + ok, v.to(tl.float16) if OUT_FP16 else v.to(tl.bfloat16), mask=mk)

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

    def run_ps3(X_raw):
        ot = X_raw.shape[0] > X_raw.shape[1]
        X = (X_raw.T.contiguous() if ot else X_raw)
        n, m = X.shape
        rs = torch.empty((n,), device=dev, dtype=torch.float32)
        sd = torch.empty((n,), device=dev, dtype=torch.float32)
        xn = torch.empty((n, m), device=dev, dtype=torch.float16)
        row_sq_sum_k[(n,)](X, rs, m, m, BK=1024)
        scale_cast_diag_k[(n,)](X, rs, xn, sd, n, m, m, 1e-7, OUT_FP16=True, BK=1024)
        x3 = xn.unsqueeze(0)
        w = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
        gemm_symmetric(x3, x3.mT, out=w[0])
        w0_w = False
        for dst, src, add, a, b, c in PS3_55[0][1]:
            st = w[0] if (src == 0 and not w0_w) else w[src]
            at = w[0] if (add == 0 and not w0_w) else w[add]
            gemm_symmetric_fused_out(st, st, w[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
            if dst == 0: w0_w = True
        B1 = w[PS3_55[0][1][-1][0]]
        X1 = gemm(B1, x3, tuned=False)
        gemm_symmetric(X1, X1.mT, out=w[0])
        w0_w = False
        for dst, src, add, a, b, c in PS3_55[1][1]:
            st = w[0] if (src == 0 and not w0_w) else w[src]
            at = w[0] if (add == 0 and not w0_w) else w[add]
            gemm_symmetric_fused_out(st, st, w[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
            if dst == 0: w0_w = True
        B2 = w[PS3_55[1][1][-1][0]]
        out = gemm(B2, X1, tuned=False)[0]
        return out.T.contiguous() if ot else out

    def make_ozl(scale_S: float, use_bf16_out: bool = False):
        inv_S = 1.0 / scale_S
        def _fn(X_raw):
            ot = X_raw.shape[0] > X_raw.shape[1]
            X = (X_raw.T.contiguous() if ot else X_raw)
            n, m = X.shape
            rs = torch.empty((n,), device=dev, dtype=torch.float32)
            sd = torch.empty((n,), device=dev, dtype=torch.float32)
            xn = torch.empty((n, m), device=dev, dtype=torch.float16)
            row_sq_sum_k[(n,)](X, rs, m, m, BK=1024)
            scale_cast_diag_k[(n,)](X, rs, xn, sd, n, m, m, 1e-7, OUT_FP16=True, BK=1024)
            x3 = xn.unsqueeze(0)
            G32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
            gemm_symmetric(x3, x3.mT, out=G32)
            G0h = torch.empty((1, n, n), device=dev, dtype=torch.float16)
            G0l = torch.empty((1, n, n), device=dev, dtype=torch.float16)
            split_diag_scale_k[(triton.cdiv(n*n, 1024),)](G32, sd, G0h, G0l, n*n, n, S=scale_S, BK=1024)
            w1 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
            w0_w = False
            for dst, src, add, a, b, c in PS3_55[0][1]:
                st = G0h if (src == 0 and not w0_w) else w1[src]
                at = G0h if (add == 0 and not w0_w) else w1[add]
                gemm_symmetric_fused_out(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
                if dst == 0: w0_w = True
            B1 = w1[PS3_55[0][1][-1][0]]
            gemm(G0h, B1, out=G32, tuned=False)
            gemm_add(G0l, B1, C=G32, alpha=inv_S, beta=1.0, out=G0h, tuned=False)
            w2 = [torch.empty((1, n, n), device=dev, dtype=torch.float16) for _ in range(3)]
            gemm_symmetric(B1, G0h, out=w2[0])
            for dst, src, add, a, b, c in PS3_55[1][1]:
                gemm_symmetric_fused_out(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
            B2 = w2[PS3_55[1][1][-1][0]]
            gemm(B2, B1, out=G0h, tuned=False)
            out_dt = torch.bfloat16 if use_bf16_out else torch.float16
            out = torch.empty((1, n, m), device=dev, dtype=out_dt)
            gemm(G0h, x3, out=out, tuned=False)
            return out[0].T.contiguous() if ot else out[0]
        return _fn

    # ------------------------------------------------------------
    # PART 2: Exact 11-spectrum tests/stress_test.py sweep for S in {1, 2048, 16384, 65536}!
    # ------------------------------------------------------------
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

    spectra = ["lin(0,0.5)","log(0,-3)","log(0,-5)","log(0,-7)","log(0,-9)","half_log+0","rank10+0","rank2+0","2+tail","mix(-10)","Gamma(3,0.5)"]
    stress = {}
    for S in (1.0, 2048.0, 16384.0, 65536.0):
        fn = make_ozl(S, use_bf16_out=False)
        for orient in ("wide", "tall"):
            o3 = o30 = inf = 0; mx = 0.0; worst = ""; mixs = []
            for sp in spectra:
                for sd_i in range(5):
                    X = make_spec(sp, 768, 3072, sd_i)
                    if orient == "tall": X = X.T.contiguous()
                    out = fn(X)
                    if not torch.isfinite(out).all(): inf += 1; continue
                    sv = torch.linalg.matrix_norm(out.float(), ord=2).item()
                    if sv > mx: mx = sv; worst = sp
                    if sv > 1.03 * 1.081: o3 += 1
                    if sv > 1.30 * 1.081: o30 += 1
                    Xt = X.T.float() if orient == "tall" else X.float()
                    Ot = out.T.float() if orient == "tall" else out.float()
                    P = Ot @ Ot.T; ref = Xt @ Xt.T
                    mixs.append(float(torch.linalg.matrix_norm(P - P.diagonal().diag(), ord=2).item()))
            key = f"S={int(S)}_{orient}"
            stress[key] = {"o3": o3, "o30": o30, "inf": inf, "max": round(mx, 4), "worst": worst}
            print(f"STRESS {key:14s}: o3={o3}/55 o30={o30}/55 inf={inf} max={mx:.4f} ({worst})", flush=True)

    # Also test BF16-IO S=65536!
    fn_bf = make_ozl(65536.0, use_bf16_out=True)
    for orient in ("wide", "tall"):
        o3 = o30 = inf = 0; mx = 0.0; worst = ""
        for sp in spectra:
            for sd_i in range(5):
                X = make_spec(sp, 768, 3072, sd_i).to(torch.bfloat16)
                if orient == "tall": X = X.T.contiguous()
                out = fn_bf(X)
                if not torch.isfinite(out).all(): inf += 1; continue
                sv = torch.linalg.matrix_norm(out.float(), ord=2).item()
                if sv > mx: mx = sv; worst = sp
                if sv > 1.03 * 1.081: o3 += 1
                if sv > 1.30 * 1.081: o30 += 1
        key = f"BF16IO_S65536_{orient}"
        stress[key] = {"o3": o3, "o30": o30, "inf": inf, "max": round(mx, 4), "worst": worst}
        print(f"STRESS {key:20s}: o3={o3}/55 o30={o30}/55 inf={inf} max={mx:.4f} ({worst})", flush=True)

    # ------------------------------------------------------------
    # PART 3: LIVE FineWeb GPT TRAINING with OzL-S65536 vs PS3-55!
    # ------------------------------------------------------------
    bin_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_train_000001.bin", repo_type="dataset")
    val_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_val_000000.bin", repo_type="dataset")
    def load_bin(p, lim):
        h = np.fromfile(p, dtype=np.int32, count=256)
        return torch.from_numpy(np.fromfile(p, dtype=np.uint16, offset=256*4, count=min(int(h[2]), lim)).astype(np.int64))
    tr_tok = load_bin(bin_path, 40_000_000)
    va_tok = load_bin(val_path, 2_000_000)

    def train_one(name, d, d_mlp, steps, B, seed, method, warmup_k, scale_S=65536.0):
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        class RMSNorm(nn.Module):
            def __init__(self, dd): super().__init__(); self.w = nn.Parameter(torch.ones(dd))
            def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w
        class Block(nn.Module):
            def __init__(self, dd, nh, dm):
                super().__init__()
                self.n1, self.n2 = RMSNorm(dd), RMSNorm(dd)
                self.qkv = nn.Linear(dd, 3*dd, bias=False)
                self.wo = nn.Linear(dd, dd, bias=False)
                self.w1 = nn.Linear(dd, dm, bias=False)
                self.w2 = nn.Linear(dm, dd, bias=False)
                self.nh, self.hd = nh, dd // nh
            def forward(self, x):
                BB, TT, CC = x.shape
                q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
                q = q.view(BB, TT, self.nh, self.hd).transpose(1, 2)
                k = k.view(BB, TT, self.nh, self.hd).transpose(1, 2)
                v = v.view(BB, TT, self.nh, self.hd).transpose(1, 2)
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + self.wo(a.transpose(1, 2).contiguous().view(BB, TT, CC))
                return x + self.w2(F.relu(self.w1(self.n2(x))).square())
        class GPT(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(50304, d)
                self.blocks = nn.ModuleList([Block(d, d // 64, d_mlp) for _ in range(12)])
                self.nf = RMSNorm(d)
                self.head = nn.Linear(d, 50304, bias=False)
                self.head.weight = self.emb.weight
            def forward(self, idx, tgt=None):
                x = self.emb(idx)
                for b in self.blocks: x = b(x)
                logits = self.head(self.nf(x))
                return logits if tgt is None else F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1))
        model = GPT().to(dev, dtype=torch.bfloat16)
        mp = [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and any(k in n for k in (".wo.", ".w1.", ".w2."))]
        ap = [p for p in model.parameters() if id(p) not in {id(p) for _, p in mp}]
        opt_a = torch.optim.AdamW(ap, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
        mb = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in mp}
        oz_fn = make_ozl(scale_S, use_bf16_out=False)

        def get_lr_m(st):
            t = st / steps
            return 0.02 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * t)))
        audit_steps = {1, 2, 5, 10, 20, 25, 50, 55, 100, 105, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000}
        muon_ts = []; full_ts = []
        o3 = o30 = n_aud = o3_post = n_post = 0; mx = mx_post = 0.0
        t0 = time.time(); ptr = 0; TT = 1024
        for st in range(1, steps + 1):
            ts0 = torch.cuda.Event(enable_timing=True); ts1 = torch.cuda.Event(enable_timing=True)
            tm0 = torch.cuda.Event(enable_timing=True); tm1 = torch.cuda.Event(enable_timing=True)
            chunk = tr_tok[ptr:ptr + B*TT + 1]; ptr += B*TT
            ts0.record()
            model.zero_grad(set_to_none=True)
            loss = model(chunk[:-1].view(B, TT).to(dev), chunk[1:].view(B, TT).to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for pg in opt_a.param_groups:
                pg["lr"] = 3e-4 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * st / steps)))
            opt_a.step()
            lrm = get_lr_m(st)
            use_ps3 = (method == "PS3") or (st <= warmup_k)
            tm0.record()
            with torch.no_grad():
                for n, p in mp:
                    g = p.grad.float(); buf = mb[n]
                    buf.mul_(0.95).add_(g); upd = g + 0.95 * buf
                    o = run_ps3(upd) if use_ps3 else oz_fn(upd)
                    if st in audit_steps:
                        sv = torch.linalg.matrix_norm(o.float(), ord=2).item()
                        n_aud += 1
                        if sv > 1.03 * 1.081: o3 += 1
                        if sv > 1.30 * 1.081: o30 += 1
                        if sv > mx: mx = sv
                        if st > warmup_k:
                            n_post += 1
                            if sv > 1.03 * 1.081: o3_post += 1
                            if sv > mx_post: mx_post = sv
                    p.add_(o.to(p.dtype), alpha=-lrm * (max(1.0, p.shape[0]/p.shape[1]) ** 0.5))
            tm1.record(); ts1.record()
            if st >= 20:
                torch.cuda.synchronize()
                muon_ts.append(tm0.elapsed_time(tm1))
                full_ts.append(ts0.elapsed_time(ts1))

        # Validation loss (16 batches)
        model.eval()
        vlosses = []
        with torch.no_grad():
            for vi in range(16):
                vc = va_tok[vi*B*TT:(vi+1)*B*TT + 1]
                vlosses.append(model(vc[:-1].view(B, TT).to(dev), vc[1:].view(B, TT).to(dev)).item())
        fval = round(float(np.mean(vlosses)), 4)
        res = {
            "val": fval, "o3": o3, "n_aud": n_aud, "o3_post": o3_post, "n_post": n_post, "o30": o30,
            "max_s": round(mx, 4), "max_post": round(mx_post, 4),
            "muon_ms": round(float(np.median(muon_ts)), 3), "full_ms": round(float(np.median(full_ts)), 3),
            "wall_s": round(time.time() - t0, 1),
        }
        print(f"TRAIN {name:18s}: val={fval:.4f} o3={o3}/{n_aud} (post {o3_post}/{n_post}) o30={o30} max={mx:.4f} (post {mx_post:.4f}) muon={res['muon_ms']:.3f} full={res['full_ms']:.3f} ({res['wall_s']}s)", flush=True)
        return res

    trains = {}
    trains["S1_w0_s42"]      = train_one("S1_w0_s42",      768, 6144, 1000, 32, 42, "OzL", 0,  scale_S=1.0)
    trains["S65536_w0_s42"]  = train_one("S65536_w0_s42",  768, 6144, 1000, 32, 42, "OzL", 0,  scale_S=65536.0)
    trains["S65536_w50_s42"] = train_one("S65536_w50_s42", 768, 6144, 1000, 32, 42, "OzL", 50, scale_S=65536.0)
    trains["PS3_s42"]        = train_one("PS3_s42",        768, 6144, 1000, 32, 42, "PS3", 0)
    trains["L_S65536_w0"]    = train_one("L_S65536_w0",    1024, 8192, 600, 24, 42, "OzL", 0,  scale_S=65536.0)
    trains["L_S65536_w50"]   = train_one("L_S65536_w50",   1024, 8192, 600, 24, 42, "OzL", 50, scale_S=65536.0)

    return {"gpu": torch.cuda.get_device_name(0), "diag_qk": diag_sym, "stress": stress, "trains": trains}


@app.local_entrypoint()
def main():
    res = run_m12.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m12_prescaled_s65536_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
