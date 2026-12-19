"""
EXPERIMENT M8: Surgical Diagnosis & Elimination of the 1.13-1.15 Post-Warmup Band in Polar-Ozaki-Lite (B200)
Trains a 12L d=768 d_mlp=6144 GPT briefly (to step 300), captures ALL 36 real momentum matrices at steps {10, 50, 100, 300},
then runs line-by-line EXACT FP64 substitution ablations of Algorithm 1:
  - baseline OzLite (dfix)
  - swap line 3 (C1) -> FP64 / FP32 / 2-limb(B1h,B1l) / PS3-55 C1 + C2 exact
  - swap line 4 (Y) -> FP64 / exact (G0 B1)
  - swap line 5 (G1) -> FP64 / full (no sym) / 2-limb
  - swap line 6 (C2) -> FP64 / FP32
  - swap line 7 (M) -> FP64 / 2-limb (B2 B1h + B2 B1l) / FP32 accum
  - swap line 8 (MX) -> FP64
  - test FP16-split C1 (last 1 or 2 squarings in 2-limb Ozaki or FP32 -> split B1h+B1l)
  - test C1 in TF32/FP32 on actual B200 & measure exact latency cost!
  - test damping/scaling coefficient (e.g. X_scaled * 0.99 or line 7 M *= scale or C2-retune)
  - test BOTH post-warmup (steps 100, 300) AND early (steps 10, 50) layers!
"""
import json, pathlib, modal

app = modal.App("oz-m8-kill-band-b200")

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


def _eval_c(circuit, X, fp_dtype):
    """Evaluate a PS3-55 circuit (list of (dst, src, add, a, b, c)) in given dtype."""
    import torch
    n = X.shape[-1]
    I = torch.eye(n, device=X.device, dtype=fp_dtype)
    w = [None, None, None]
    w0_written = False
    for dst, src, add, a, b, c in circuit[1]:
        s_t = X if (src == 0 and not w0_written) else w[src]
        a_t = X if (add == 0 and not w0_written) else w[add]
        if fp_dtype == torch.float64:
            out = (s_t @ s_t) * a + a_t * b + c * I
        else:
            out = ((s_t @ s_t).float() * a + a_t.float() * b + c * I.float()).to(fp_dtype)
        w[dst] = out
        if dst == 0:
            w0_written = True
    return w[circuit[1][-1][0]]


@app.function(image=image, gpu="B200", timeout=600)
def run_m8() -> dict:
    import sys, math, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch={str(torch.__version__)}", flush=True)

    # Download one shard of fineweb10B-gpt2 (same as M1)
    bin_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_train_000001.bin", repo_type="dataset")
    header = np.fromfile(bin_path, dtype=np.int32, count=256)
    ntok = int(header[2])
    tokens = np.fromfile(bin_path, dtype=np.uint16, offset=256 * 4, count=min(ntok, 12_000_000)).astype(np.int64)
    tokens_t = torch.from_numpy(tokens)

    # Build exact same 12L d=768 d_mlp=6144 model
    torch.manual_seed(42)
    class RMSNorm(nn.Module):
        def __init__(self, d): super().__init__(); self.w = nn.Parameter(torch.ones(d))
        def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w
    class Block(nn.Module):
        def __init__(self, d=768, nh=12, d_mlp=6144):
            super().__init__()
            self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
            self.qkv = nn.Linear(d, 3*d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            self.w1 = nn.Linear(d, d_mlp, bias=False)
            self.w2 = nn.Linear(d_mlp, d, bias=False)
            self.nh, self.hd = nh, d // nh
        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
            q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
            k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
            v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.wo(a.transpose(1, 2).contiguous().view(B, T, C))
            h = F.relu(self.w1(self.n2(x))).square()
            return x + self.w2(h)
    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50304, 768)
            self.blocks = nn.ModuleList([Block() for _ in range(12)])
            self.nf = RMSNorm(768)
            self.head = nn.Linear(768, 50304, bias=False)
            self.head.weight = self.emb.weight
        def forward(self, idx, tgt=None):
            x = self.emb(idx)
            for b in self.blocks: x = b(x)
            logits = self.head(self.nf(x))
            if tgt is None: return logits
            return F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1))

    model = GPT().to(dev, dtype=torch.bfloat16)
    muon_params = [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and any(k in n for k in (".wo.", ".w1.", ".w2."))]
    muon_set = {id(p) for _, p in muon_params}
    adam_params = [p for p in model.parameters() if id(p) not in muon_set]
    opt_adam = torch.optim.AdamW(adam_params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    m_bufs = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in muon_params}

    def ps3_exact_fp16(X_raw):
        orig_t = X_raw.shape[0] > X_raw.shape[1]
        X = X_raw.T.contiguous() if orig_t else X_raw
        Xf = X.float()
        Xn = (Xf / (Xf.norm() + 1e-7)).to(torch.float16).unsqueeze(0).contiguous()
        G0 = gemm_symmetric(Xn, Xn.mT)
        B1 = _eval_c(PS3_55[0], G0[0], torch.float16).unsqueeze(0)
        X1 = gemm(B1, Xn, tuned=False)
        G1 = gemm_symmetric(X1, X1.mT)
        B2 = _eval_c(PS3_55[1], G1[0], torch.float16).unsqueeze(0)
        out = gemm(B2, X1, tuned=False)[0]
        return out.T.contiguous() if orig_t else out

    # Capture real momentum tensors at steps {10, 50, 100, 300}
    snaps = {}
    ptr = 0
    B, T = 32, 1024
    for step in range(1, 301):
        chunk = tokens_t[ptr:ptr + B*T + 1]; ptr += B*T
        idx = chunk[:-1].view(B, T).to(dev)
        tgt = chunk[1:].view(B, T).to(dev)
        model.zero_grad(set_to_none=True)
        loss = model(idx, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_adam.step()
        with torch.no_grad():
            for n, p in muon_params:
                g = p.grad.float()
                buf = m_bufs[n]
                buf.mul_(0.95).add_(g)
                upd = g + 0.95 * buf
                if step in (10, 50, 100, 300):
                    snaps[(step, n)] = upd.detach().clone().cpu()
                o = ps3_exact_fp16(upd)
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.add_(o.to(p.dtype), alpha=-0.02 * scale)
        if step in (10, 50, 100, 300):
            print(f"Captured step {step}, loss={loss.item():.4f}", flush=True)

    # Also test: what does the ACTUAL spectrum of post-warmup (step 100, 300) layers look like?
    def run_variant(X_raw, mode):
        orig_t = X_raw.shape[0] > X_raw.shape[1]
        X = (X_raw.T.contiguous() if orig_t else X_raw).to(dev, dtype=torch.float64)
        nf = X.norm() + 1e-7
        Xn64 = X / nf
        Xn16 = Xn64.to(torch.float16)
        n = Xn64.shape[0]
        I16 = torch.eye(n, device=dev, dtype=torch.float16)
        I64 = torch.eye(n, device=dev, dtype=torch.float64)
        G0_64 = Xn64 @ Xn64.T
        G0_32 = (Xn16.float() @ Xn16.float().T)
        # diag fix from FP32 row norms
        row_sq = (X.float() * X.float()).sum(dim=1) / (float(nf.item()) ** 2)
        G0_32_df = G0_32.clone()
        G0_32_df.diagonal().copy_(row_sq)
        G0h = G0_32_df.to(torch.float16)
        G0l = (G0_32_df - G0h.float()).to(torch.float16)

        def eval_c1_2limb(G_h, G_l, circuit):
            # Track (high, low) FP16 pair through every squaring in circuit[1]!
            w_h = [None, None, None]; w_l = [None, None, None]
            w0_w = False
            for dst, src, add, a, b, c in circuit[1]:
                sh = G_h if (src == 0 and not w0_w) else w_h[src]
                sl = G_l if (src == 0 and not w0_w) else w_l[src]
                ah = G_h if (add == 0 and not w0_w) else w_h[add]
                al = G_l if (add == 0 and not w0_w) else w_l[add]
                # 3-product Karatsuba-Ozaki in FP32 accum
                p = (sh.float() @ sh.float()) + (sh.float() @ sl.float()) + (sl.float() @ sh.float())
                acc = p * a + (ah.float() + al.float()) * b + c * I64.float()
                oh = acc.to(torch.float16)
                ol = (acc - oh.float()).to(torch.float16)
                w_h[dst] = oh; w_l[dst] = ol
                if dst == 0: w0_w = True
            idx = circuit[1][-1][0]
            return w_h[idx], w_l[idx]

        def eval_c1_partial_2l(G_h, G_l, circuit, k_last_fp32):
            # First (5 - k) steps single-limb FP16, last k steps FP32 -> split (B1h, B1l)
            w = [None, None, None]; w0_w = False
            steps = circuit[1]
            for si, (dst, src, add, a, b, c) in enumerate(steps):
                s_t = G_h if (src == 0 and not w0_w) else w[src]
                a_t = G_h if (add == 0 and not w0_w) else w[add]
                if si < len(steps) - k_last_fp32:
                    acc = (s_t.float() @ s_t.float()) * a + a_t.float() * b + c * I64.float()
                    w[dst] = acc.to(torch.float16)
                else:
                    s_f = s_t.float()
                    a_f = a_t.float()
                    w[dst] = (s_f @ s_f) * a + a_f * b + c * I64.float()
                if dst == 0: w0_w = True
            B1_32 = w[steps[-1][0]].float()
            B1h = B1_32.to(torch.float16)
            B1l = (B1_32 - B1h.float()).to(torch.float16)
            return B1h, B1l

        # Helper to run C2 in FP16 or FP64
        def eval_c2(G1, dt):
            return _eval_c(PS3_55[1], G1.to(dt), dt)

        def eval_c1_fp32(G32):
            return _eval_c(PS3_55[0], G32.double(), torch.float64).float()

        # Default OzLite
        if mode == "ps3_ref":
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            X1 = (B1.float() @ Xn16.float()).to(torch.float16)
            G1 = (X1.float() @ X1.float().T).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            out = (B2.float() @ X1.float()).to(torch.float16)
        elif mode == "ozl_base":
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y = (G0h.float() @ B1.float() + G0l.float() @ B1.float()).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_fp64":
            B1 = _eval_c(PS3_55[0], G0h.double(), torch.float64).to(torch.float16)
            Y = (G0h.float() @ B1.float() + G0l.float() @ B1.float()).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_y_fp64":
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y = (G0_64 @ B1.double()).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_g1_fp64":
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y = (G0h.float() @ B1.float() + G0l.float() @ B1.float()).to(torch.float16)
            G1 = (B1.double() @ Y.double()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c2_fp64":
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y = (G0h.float() @ B1.float() + G0l.float() @ B1.float()).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float64).to(torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_m_fp64":
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y = (G0h.float() @ B1.float() + G0l.float() @ B1.float()).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.double() @ B1.double()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_fp32_out16":
            B1 = eval_c1_fp32(G0h.float()).to(torch.float16)
            Y = (G0h.float() @ B1.float() + G0l.float() @ B1.float()).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_fp32_y32_g1_16":
            B1_32 = eval_c1_fp32(G0_32_df)
            Y32 = G0_32_df @ B1_32
            G1 = (B1_32 @ Y32).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1_32).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_bf16_split_y_g1":
            # Full 2-limb C1 + 2-limb Y + 2-limb G1 + 2-limb M (B2*B1h + B2*B1l)!!
            B1h, B1l = eval_c1_2limb(G0h, G0l, PS3_55[0])
            B1_32 = B1h.float() + B1l.float()
            Y32 = G0_32_df @ B1_32
            G1 = (B1_32 @ Y32).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1h.float() + B2.float() @ B1l.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_2l_b1h_only_m":
            B1h, B1l = eval_c1_2limb(G0h, G0l, PS3_55[0])
            B1_32 = B1h.float() + B1l.float()
            Y32 = G0_32_df @ B1_32
            G1 = (B1_32 @ Y32).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1h.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_g0_32_tf32":
            # Evaluate C1 in FP32 with ONLY G0h input (no G0l in C1!)
            B1_32 = eval_c1_fp32(G0h.float())
            B1h = B1_32.to(torch.float16); B1l = (B1_32 - B1h.float()).to(torch.float16)
            Y = (G0h.float() @ B1h.float() + G0l.float() @ B1h.float() + G0h.float() @ B1l.float()).to(torch.float16)
            G1 = (B1_32 @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1h.float() + B2.float() @ B1l.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_last1_fp32_full":
            B1h, B1l = eval_c1_partial_2l(G0h, G0l, PS3_55[0], k_last_fp32=1)
            B1_32 = B1h.float() + B1l.float()
            Y = (G0_32_df @ B1_32).to(torch.float16)
            G1 = (B1_32 @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1h.float() + B2.float() @ B1l.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_last2_fp32_full":
            B1h, B1l = eval_c1_partial_2l(G0h, G0l, PS3_55[0], k_last_fp32=2)
            B1_32 = B1h.float() + B1l.float()
            Y = (G0_32_df @ B1_32).to(torch.float16)
            G1 = (B1_32 @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1h.float() + B2.float() @ B1l.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_y_g1_fp32_only":
            # KEEP C1 IN 1-LIMB FP16, keep Y in FP32, G1 in FP32 -> FP16
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y32 = G0h.float() @ B1.float() + G0l.float() @ B1.float()
            G1 = (B1.float() @ Y32).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_y32_g1_fp16_no_cast":
            # KEEP C1 1-limb FP16, Y kept in FP32 (don't round Y to FP16 before G1!)
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y32 = G0h.float() @ B1.float() + G0l.float() @ B1.float()
            Yh = Y32.to(torch.float16); Yl = (Y32 - Yh.float()).to(torch.float16)
            G1 = (B1.float() @ Yh.float() + B1.float() @ Yl.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_g1_2l_b1_fp32_g0_1l":
            # What if B1 is split in 2 limbs inside C1, ONLY G0h fed to C1, AND G1 is 2-limb?
            B1_32 = eval_c1_fp32(G0h.float())
            B1h = B1_32.to(torch.float16); B1l = (B1_32 - B1h.float()).to(torch.float16)
            Y = (G0h.float() @ B1h.float() + G0l.float() @ B1h.float()).to(torch.float16)
            G1 = (B1h.float() @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1h.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_1l_m_2l_only":
            # Keep C1 1-limb FP16, keep Y_oz2 FP16, G1 FP16, C2 FP32->16, check!
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y32 = G0h.float() @ B1.float() + G0l.float() @ B1.float()
            G1_32 = B1.float() @ Y32
            B2 = eval_c2(G1_32, torch.float64).to(torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_tf32_y_g1_fp16":
            # TF32 C1! (10-bit mantissa, 8-bit exp) — wait, check FP16-E5 vs BF16-E8!
            B1 = _eval_c(PS3_55[0], G0h, torch.float32) # simulate via float32 truncated? skip true tf32 below
            Y = (G0_32_df @ B1).to(torch.float16)
            G1 = (B1 @ Y.float()).to(torch.float16)
            B2 = eval_c2(G1, torch.float16)
            M = (B2.float() @ B1).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_m_fp32_out":
            # Keep EVERYTHING in FP16, ONLY accumulate G0 -> B1 -> Y -> G1 -> B2 -> M (no FP16 cast of Y and G1)!
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y32 = G0h.float() @ B1.float() + G0l.float() @ B1.float()
            G1_32 = B1.float() @ Y32
            B2 = eval_c2(G1_32, torch.float32)
            M = (B2 @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        elif mode == "ozl_c1_1l_m_fp32_g1_fp32":
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y32 = G0h.float() @ B1.float() + G0l.float() @ B1.float()
            G1_32 = B1.float() @ Y32
            B2 = _eval_c(PS3_55[1], G1_32.to(torch.float16), torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
        else:
            raise ValueError(mode)
        return torch.linalg.matrix_norm(out.float(), ord=2).item()

    modes = [
        "ps3_ref", "ozl_base",
        "ozl_c1_fp64", "ozl_y_fp64", "ozl_g1_fp64", "ozl_c2_fp64", "ozl_m_fp64",
        "ozl_c1_fp32_out16", "ozl_c1_fp32_y32_g1_16", "ozl_y_g1_fp32_only",
        "ozl_y32_g1_fp16_no_cast", "ozl_c1_bf16_split_y_g1", "ozl_c1_2l_b1h_only_m",
        "ozl_c1_last1_fp32_full", "ozl_c1_last2_fp32_full", "ozl_c1_g0_32_tf32",
        "ozl_m_fp32_out", "ozl_c1_1l_m_2l_only",
    ]

    # Run all modes on ALL 144 snapshots (4 steps x 36 layers)!
    results = {}
    lim = 1.03 * 1.081
    for m in modes:
        vals_all = []; vals_post = []
        o3_all = 0; o3_post = 0; o30_all = 0
        worst_k = None; worst_v = 0.0
        for (st, name), t in snaps.items():
            s = run_variant(t, m)
            vals_all.append(s)
            if s > lim: o3_all += 1
            if s > 1.3 * 1.081: o30_all += 1
            if st >= 100:
                vals_post.append(s)
                if s > lim: o3_post += 1
            if s > worst_v:
                worst_v = s; worst_k = f"step{st}:{name}"
        results[m] = {
            "o3_all": o3_all, "n_all": len(vals_all),
            "o3_post": o3_post, "n_post": len(vals_post),
            "o30_all": o30_all,
            "max_all": round(max(vals_all), 4),
            "max_post": round(max(vals_post), 4),
            "mean_post": round(float(np.mean(vals_post)), 4),
            "worst": worst_k,
        }
        print(f"MODE {m:26s}: all={o3_all:3d}/144 (max={max(vals_all):.4f})  post={o3_post:2d}/72 (max={max(vals_post):.4f}, mean={np.mean(vals_post):.4f})  o30={o30_all}  worst={worst_k}", flush=True)

    # Also inspect SVD spectrum of top 3 offending step-300 layers!
    specs = {}
    for (st, name), t in snaps.items():
        if st == 300 and name in ("blocks.0.w2.weight", "blocks.5.w2.weight", "blocks.11.w2.weight", "blocks.9.w2.weight", "blocks.9.wo.weight", "blocks.9.w1.weight"):
            Xf = t.to(dev, dtype=torch.float64)
            sv = torch.linalg.svdvals(Xf / Xf.norm()).cpu().numpy()
            p = sv**2 / (sv**2).sum()
            eff_rank = float(np.exp(-(p * np.log(p + 1e-30)).sum()))
            specs[f"s300:{name}"] = {"s0": round(float(sv[0]), 4), "s1": round(float(sv[1]), 4), "s_min": float(sv[-1]), "eff_rank": round(eff_rank, 2)}
    print("STEP-300 SPECTRA:", specs, flush=True)

    out = {"gpu": torch.cuda.get_device_name(0), "results": results, "spectra_s300": specs}
    return out


@app.local_entrypoint()
def main():
    res = run_m8.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m8_kill_band_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
