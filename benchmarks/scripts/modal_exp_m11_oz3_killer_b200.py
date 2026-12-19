"""
EXPERIMENT M11: Pinpoint EXACT Cause of M8's 69/144 -> 9/144 (post 27/72 -> 2/72) Breakthrough!
Is the drop from (a) G0_h+G0_l having 22 bits vs G0_32 having 24 bits (3-limb G0_h+G0_m+G0_l),
(b) G0 coming from Xn16@Xn16.T (Tensor Core RTZ) vs exact Xn64@Xn64.T (FP64),
(c) FP16 dynamic-range underflow of G0_l (<2^-24), or (d) off-diagonal G0_32 rounding?
ALSO benchmarks exact B200 CUDA Graph latency of 100% Native CuTeDSL 3-limb Y vs 2-limb Y vs PS3-55!
"""
import json, pathlib, modal

app = modal.App("oz-m11-oz3-killer-b200")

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
def run_m11() -> dict:
    import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/opt/polar-switch")
    from polar_switch.coefficients import PS3_55
    from quack.gemm_interface import gemm_symmetric, gemm, gemm_add
    from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out

    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    bin_path = hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_train_000001.bin", repo_type="dataset")
    header = np.fromfile(bin_path, dtype=np.int32, count=256)
    tokens = np.fromfile(bin_path, dtype=np.uint16, offset=256 * 4, count=min(int(header[2]), 12_000_000)).astype(np.int64)
    tokens_t = torch.from_numpy(tokens)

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
            return x + self.w2(F.relu(self.w1(self.n2(x))).square())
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
            return logits if tgt is None else F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1))

    model = GPT().to(dev, dtype=torch.bfloat16)
    muon_params = [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and any(k in n for k in (".wo.", ".w1.", ".w2."))]
    adam_params = [p for p in model.parameters() if id(p) not in {id(p) for _, p in muon_params}]
    opt_adam = torch.optim.AdamW(adam_params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    m_bufs = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in muon_params}

    def ps3_fp16(X_raw):
        ot = X_raw.shape[0] > X_raw.shape[1]
        X = (X_raw.T.contiguous() if ot else X_raw).float()
        Xn = (X / (X.norm() + 1e-7)).to(torch.float16).unsqueeze(0).contiguous()
        G0 = gemm_symmetric(Xn, Xn.mT)
        B1 = _eval_c(PS3_55[0], G0[0], torch.float16).unsqueeze(0)
        X1 = gemm(B1, Xn, tuned=False)
        G1 = gemm_symmetric(X1, X1.mT)
        B2 = _eval_c(PS3_55[1], G1[0], torch.float16).unsqueeze(0)
        out = gemm(B2, X1, tuned=False)[0]
        return out.T.contiguous() if ot else out

    snaps = {}
    ptr = 0; B, T = 32, 1024
    for step in range(1, 301):
        chunk = tokens_t[ptr:ptr + B*T + 1]; ptr += B*T
        model.zero_grad(set_to_none=True)
        loss = model(chunk[:-1].view(B, T).to(dev), chunk[1:].view(B, T).to(dev))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_adam.step()
        with torch.no_grad():
            for n, p in muon_params:
                g = p.grad.float(); buf = m_bufs[n]
                buf.mul_(0.95).add_(g); upd = g + 0.95 * buf
                if step in (10, 50, 100, 300):
                    snaps[(step, n)] = upd.detach().clone().cpu()
                o = ps3_fp16(upd)
                p.add_(o.to(p.dtype), alpha=-0.02 * (max(1.0, p.shape[0]/p.shape[1]) ** 0.5))

    def split3(G, dt_low=torch.float16):
        h = G.to(torch.float16)
        r1 = G - h.double()
        m = r1.to(torch.float16)
        r2 = r1 - m.double()
        l = r2.to(dt_low)
        return h, m, l

    def run_v(X_raw, mode):
        ot = X_raw.shape[0] > X_raw.shape[1]
        X = (X_raw.T.contiguous() if ot else X_raw).to(dev, dtype=torch.float64)
        nf = X.norm() + 1e-7
        Xn64 = X / nf
        Xn32 = Xn64.float()
        Xn16 = Xn64.to(torch.float16)
        row_sq = (X.float() ** 2).sum(dim=1) / (float(nf.item()) ** 2)
        G0_64 = Xn64 @ Xn64.T
        G0_16_32 = Xn16.float() @ Xn16.float().T
        G0_16_32_df = G0_16_32.clone(); G0_16_32_df.diagonal().copy_(row_sq)
        G0_32_32 = Xn32 @ Xn32.T
        G0_32_32_df = G0_32_32.clone(); G0_32_32_df.diagonal().copy_(row_sq)
        # ALSO test REAL QuACK FP16->FP32 G0!
        G0_qk_df = gemm_symmetric(Xn16.unsqueeze(0), Xn16.unsqueeze(0).mT, out_dtype=torch.float32)[0] if mode.startswith("qk_") else None
        if G0_qk_df is not None:
            G0_qk_df.diagonal().copy_(row_sq)

        # Common helper: once Y is computed, run exact same OzLite lines 5-8!
        def finish_from_G(G_for_c1, Y_fn):
            G0h = G_for_c1.to(torch.float16)
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y = Y_fn(G_for_c1, G0h, B1).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = _eval_c(PS3_55[1], G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn16.float()).to(torch.float16)
            return torch.linalg.matrix_norm(out.float(), ord=2).item()

        if mode == "oz2_16_df":
            def yfn(G, G0h, B1):
                G0l = (G - G0h.float()).to(torch.float16)
                return G0h.float() @ B1.float() + G0l.float() @ B1.float()
            return finish_from_G(G0_16_32_df, yfn)
        elif mode == "oz3_16_df":
            def yfn(G, G0h, B1):
                h, m, l = split3(G.double())
                return h.float() @ B1.float() + m.float() @ B1.float() + l.float() @ B1.float()
            return finish_from_G(G0_16_32_df, yfn)
        elif mode == "y_fp32_from_16df":
            return finish_from_G(G0_16_32_df, lambda G, h, B1: G @ B1.float())
        elif mode == "oz2_32_df":
            # G0 computed from Xn32@Xn32.T (NO Xn16 quantization error in G0!), 2-limb FP16!
            def yfn(G, G0h, B1):
                G0l = (G - G0h.float()).to(torch.float16)
                return G0h.float() @ B1.float() + G0l.float() @ B1.float()
            return finish_from_G(G0_32_32_df, yfn)
        elif mode == "oz3_32_df":
            def yfn(G, G0h, B1):
                h, m, l = split3(G.double())
                return h.float() @ B1.float() + m.float() @ B1.float() + l.float() @ B1.float()
            return finish_from_G(G0_32_32_df, yfn)
        elif mode == "oz2_64":
            # G0 from exact FP64, split to 2-limb FP16!
            def yfn(G, G0h, B1):
                G0l = (G - G0h.double()).to(torch.float16)
                return G0h.float() @ B1.float() + G0l.float() @ B1.float()
            return finish_from_G(G0_64, yfn)
        elif mode == "oz3_64":
            def yfn(G, G0h, B1):
                h, m, l = split3(G)
                return h.float() @ B1.float() + m.float() @ B1.float() + l.float() @ B1.float()
            return finish_from_G(G0_64, yfn)
        elif mode == "oz2_16_bf16l":
            # LOW LIMB IN BF16 (8-bit exponent -> NO FP16 subnormal underflow!)
            def yfn(G, G0h, B1):
                G0l = (G - G0h.float()).to(torch.bfloat16)
                return G0h.float() @ B1.float() + G0l.float() @ B1.float()
            return finish_from_G(G0_16_32_df, yfn)
        elif mode == "oz2_16_scaled_l":
            # Scale G0_l up by 2^11 = 2048 inside FP16 to eliminate FP16 subnormal underflow, then scale down in gemm_add(alpha=1/2048)!!
            def yfn(G, G0h, B1):
                S = 2048.0
                G0l_s = ((G - G0h.float()) * S).to(torch.float16)
                return G0h.float() @ B1.float() + (G0l_s.float() @ B1.float()) / S
            return finish_from_G(G0_16_32_df, yfn)
        elif mode == "oz2_64_scaled_l":
            def yfn(G, G0h, B1):
                S = 2048.0
                G0l_s = ((G - G0h.double()) * S).to(torch.float16)
                return G0h.float() @ B1.float() + (G0l_s.float() @ B1.float()) / S
            return finish_from_G(G0_64, yfn)
        elif mode == "y_fp64_from_64":
            return finish_from_G(G0_64, lambda G, h, B1: G @ B1.double())
        elif mode == "oz2_16_24bit_g0_32_df":
            # Exact G0 from Xn16@Xn16.T via FP64 (zero FP32 rounding in G0!)
            G0_16_64 = Xn16.double() @ Xn16.double().T
            G0_16_64.diagonal().copy_(row_sq.double())
            return finish_from_G(G0_16_64, lambda G, h, B1: G @ B1.double())
        elif mode == "oz2_16_64_2l":
            # Exact G0 from Xn16@Xn16.T (FP64), split to 2-limb FP16
            G0_16_64 = Xn16.double() @ Xn16.double().T
            G0_16_64.diagonal().copy_(row_sq.double())
            def yfn(G, G0h, B1):
                G0l = (G - G0h.double()).to(torch.float16)
                return G0h.float() @ B1.float() + G0l.float() @ B1.float()
            return finish_from_G(G0_16_64, yfn)
        elif mode == "oz2_16_64_3l":
            G0_16_64 = Xn16.double() @ Xn16.double().T
            G0_16_64.diagonal().copy_(row_sq.double())
            def yfn(G, G0h, B1):
                h, m, l = split3(G)
                return h.float() @ B1.float() + m.float() @ B1.float() + l.float() @ B1.float()
            return finish_from_G(G0_16_64, yfn)
        elif mode == "qk_oz2":
            def yfn(G, G0h, B1):
                G0l = (G - G0h.float()).to(torch.float16)
                return G0h.float() @ B1.float() + G0l.float() @ B1.float()
            return finish_from_G(G0_qk_df, yfn)
        elif mode == "qk_oz3":
            def yfn(G, G0h, B1):
                h, m, l = split3(G.double())
                return h.float() @ B1.float() + m.float() @ B1.float() + l.float() @ B1.float()
            return finish_from_G(G0_qk_df, yfn)
        elif mode == "qk_oz2_s2048":
            def yfn(G, G0h, B1):
                S = 2048.0
                G0l_s = ((G - G0h.float()) * S).to(torch.float16)
                return G0h.float() @ B1.float() + (G0l_s.float() @ B1.float()) / S
            return finish_from_G(G0_qk_df, yfn)
        elif mode == "oz2_64_c1_64_check":
            def yfn(G, G0h, B1):
                G0l = (G - G0h.double()).to(torch.float16)
                return G0h.float() @ B1.float() + G0l.float() @ B1.float()
            return finish_from_G(G0_64, yfn)
        elif mode == "oz2_32_no_xn16_apply":
            # Keep G0_32_32_df AND apply M to Xn32!
            G0h = G0_32_32_df.to(torch.float16)
            B1 = _eval_c(PS3_55[0], G0h, torch.float16)
            Y = (G0_32_32_df @ B1.float()).to(torch.float16)
            G1 = (B1.float() @ Y.float()).to(torch.float16)
            B2 = _eval_c(PS3_55[1], G1, torch.float16)
            M = (B2.float() @ B1.float()).to(torch.float16)
            out = (M.float() @ Xn32).to(torch.float16)
            return torch.linalg.matrix_norm(out.float(), ord=2).item()
        raise ValueError(mode)

    modes = [
        "oz2_16_df", "oz3_16_df", "y_fp32_from_16df",
        "oz2_16_bf16l", "oz2_16_scaled_l",
        "oz2_16_24bit_g0_32_df", "oz2_16_64_2l", "oz2_16_64_3l",
        "oz2_32_df", "oz3_32_df", "oz2_32_no_xn16_apply",
        "oz2_64", "oz3_64", "oz2_64_scaled_l", "y_fp64_from_64",
        "qk_oz2", "qk_oz3", "qk_oz2_s2048",
    ]
    lim = 1.03 * 1.081
    results = {}
    for m in modes:
        va = []; vp = []; oa = 0; op = 0; o30 = 0
        for (st, name), t in snaps.items():
            s = run_v(t, m)
            va.append(s)
            if s > lim: oa += 1
            if s > 1.3 * 1.081: o30 += 1
            if st >= 100:
                vp.append(s)
                if s > lim: op += 1
        results[m] = {"o3_all": oa, "o3_post": op, "o30": o30, "max_all": round(max(va), 4), "max_post": round(max(vp), 4), "mean_post": round(float(np.mean(vp)), 4)}
        print(f"MODE {m:24s}: all={oa:2d}/144 (max={max(va):.4f})  post={op:2d}/72 (max={max(vp):.4f}, mean={np.mean(vp):.4f})  o30={o30}", flush=True)

    # Also test exact B200 CUDA Graph latency of 3-limb Y vs 2-limb Y!
    lat = {}
    for n in (768, 2048, 4096):
        G0h = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        G0m = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        G0l = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        B1 = torch.randn((1, n, n), device=dev, dtype=torch.float16)
        Y32 = torch.empty((1, n, n), device=dev, dtype=torch.float32)
        Y = torch.empty((1, n, n), device=dev, dtype=torch.float16)
        def cg(fn):
            for _ in range(10): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(60):
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            return round(float(np.median(ts)), 4)
        def y2():
            gemm(G0h, B1, out=Y32, tuned=False)
            gemm_add(G0l, B1, C=Y32, out=Y, tuned=False)
        def y3():
            gemm(G0h, B1, out=Y32, tuned=False)
            gemm_add(G0m, B1, C=Y32, out=Y32, tuned=False)
            gemm_add(G0l, B1, C=Y32, out=Y, tuned=False)
        t2, t3 = cg(y2), cg(y3)
        lat[str(n)] = {"y2_ms": t2, "y3_ms": t3, "delta_ms": round(t3 - t2, 4)}
        print(f"LAT Y n={n}: 2L={t2:.4f}ms  3L={t3:.4f}ms  delta=+{t3-t2:.4f}ms", flush=True)

    return {"gpu": torch.cuda.get_device_name(0), "results": results, "y_lat": lat}


@app.local_entrypoint()
def main():
    res = run_m11.remote()
    out_p = pathlib.Path("/Users/yigitkucuk/.gemini/antigravity/brain/ac800ac1-ea91-4bd4-aa0f-dfc8e210de97/scratch/modal_results/exp_m11_oz3_killer_b200.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("Saved", out_p)
