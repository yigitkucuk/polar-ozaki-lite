# polar-ozaki-lite

Single-pass **`(3α + 17)n³`** Muon polar orthogonalization for NVIDIA H100 (SM 9.0) and B200 (SM 10.0), breaking the `6αn³` rectangular floor of Gram Newton–Schulz (GNS / Dion3) and Polar Switch (`PS3-55`).

[Website](https://yigitkucuk.com/polar-ozaki-lite/) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25425274) · [Paper (`main.pdf`, 23 pp.)](paper/main.pdf) · [Benchmarks (`50` raw JSONs)](benchmarks/results) · [4-line GNS Fix](repro/fix_gns_noncommutativity.patch) · [License (MIT)](LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/figures/fig9_vs_standard_muon_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="paper/figures/fig9_vs_standard_muon_light.png">
    <img src="paper/figures/fig9_vs_standard_muon_light.png" width="100%" alt="Polar-Ozaki-Lite vs Polar Express and Polar Switch">
  </picture>
</p>

## Quickstart

```bash
pip install -e ".[cuda]"
# or pinned release tag:
pip install "polar-ozaki-lite[cuda] @ git+https://github.com/yigitkucuk/polar-ozaki-lite.git@v0.1.0"
```

```python
import torch
from polar_ozaki_lite import polar_ozaki_lite, Workspace

x = torch.randn(4096, 16384, device="cuda", dtype=torch.bfloat16)

# Drop-in BF16-in / BF16-out (or FP16; auto-transposes tall matrices; supports 3D MoE batches [E, n, m])
y = polar_ozaki_lite(x)

# Zero-overshoot preset (0/2,016 live GPT >3%; requires min(shape) % 128 == 0)
y = polar_ozaki_lite(x, circuit="ps3_64", low_limb="bf16")

# 2-buffer preset (+1n² in-place; 0/110 stress max 1.0903, 0/576 live d=1024 max 1.1039)
y = polar_ozaki_lite(x, circuit="ps2_64", low_limb="fp16_scaled")

# Zero-allocation / CUDA Graph usage
ws = Workspace.allocate(batch=1, n=4096, circuit="ps3_55", low_limb="fp16_scaled", device="cuda")
out = torch.empty_like(x)
polar_ozaki_lite(x, workspace=ws, out=out)
```

*(Pinned H100/B200 benchmark environment: `torch==2.14.0+cu130`, `quack-kernels==0.6.5`, `nvidia-cutlass-dsl==4.8.0`, and `triton==3.9.0` installed with `--no-deps`. Default `fp16_scaled` runs 100% native CuTeDSL GEMMs with zero Triton GEMMs; Line 2's elementwise split and Line 4's two-call `gemm` + `gemm_add` are not yet fused into one CuTeDSL kernel.)*

## Key Results (H100 & B200, CUDA Graphs)

| Workload | Baseline | Polar-Ozaki-Lite | Speedup / Stability |
|---|---:|---:|---:|
| B200 FP16 `4096×131072` (`α=32`) | PE `34.25 ms` / PS3 `11.05 ms` | **`6.19 ms`** | **`5.53×` PE / `1.78×` PS3** |
| H100 FP16 `4096×131072` (`α=32`) | PE `67.14 ms` / PS3 `22.93 ms` | **`12.75 ms`** | **`5.27×` PE / `1.80×` PS3** |
| B200 BF16-IO `4096×131072` (live cast) | PE `31.84 ms` | **`6.12 ms`** | **`5.20×` PE** (`0/220` vs `55/55 >3%`) |
| B200 Llama-3-405B FFN `16384×53248` | PE `244.94 ms` / PS3 `100.25 ms` | **`90.61 ms`** | **`2.70×` PE / `1.11×` PS3** |
| B200 Mega `12288×98304` (1.21B params) | PE `234.69 ms` / PS3 `81.95 ms` | **`57.97 ms`** | **`4.05×` PE / `1.41×` PS3** |
| B200 Batched MoE `[32, 1024, 16384]` | PE `10.01 ms` / PS3 `3.71 ms` | **`2.50 ms`** | **`4.00×` PE / `1.49×` PS3** |
| Live FineWeb GPT (`w=50`, `2,016` audits) | `S=1`: `352/2,016 >3%` | `S=2¹⁶`: `4/2,016` · `PS3_64+BF16L`: **`0/2,016`** | **`-98.9%` / `-100.0%`** (`max ≤ 1.1131`) |

- **Sweep wins:** **42/42** native CuTeDSL at `α ≥ 2.57` up to `n=8192, α=32` (including DeepSeek-V3/V4's `7168×18432` on both chips), **46/46** vs `FIX1`-GNS, **30/30** BF16-IO E2E (up to `1.75×`, `0/220` vs `55/55 >3%`), and **6/6** batched MoE (`PS3 == OzL` norms to `0.01`).
- **Live GPT (`d=768, d_mlp=6144` & `d=1024, d_mlp=8192`):** 3-seed val parity (`5.1113 ± 0.0019` vs PS3-55 `5.1113 ± 0.0016` at `S=2¹⁶`, `+0.7 µs` fused Triton at `n=4096`); `BF16 G0_l` hits `1/2,016` (best `d=1024` val `5.4477` vs PS3-55 `5.4486` / `FIX1` `5.4626`); `PS3_64 + S=2¹⁶` reaches `0/220` stress (`max 1.0744`, tighter than PS3-55's `1.0813`); full `d=1024` fwd+bwd+opt step drops **`-1.76%` vs `FIX1`** (`-0.48%` vs PS3-55).
- **Memory:** `+2n²` in-place (`+16/+64/256 MiB` at `n=2k/4k/8k`; `+1n²` with `ps2_64`). Out-of-place callers **save `(α−2)n²`** (`805 MB` at `8192×65536`).
- **Scope:** Accelerates Muon's orthogonalization kernel (orthogonal to Dion3's multi-GPU comms). `100B+` token pretraining runs remain future work.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/figures/fig10_zero2016_and_mega16k_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="paper/figures/fig10_zero2016_and_mega16k_light.png">
    <img src="paper/figures/fig10_zero2016_and_mega16k_light.png" width="100%" alt="Staircase to 0/2,016, 1.21B-param mega-scale B200, and H100 cuBLASLt K=128 promotion match">
  </picture>
</p>

## `v9` Additions: Blackwell `NVFP4`, Batched MoE, and `3α+16` FP8 Pareto

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="paper/figures/fig11_v9_nvfp4_moe_l4fp8_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="paper/figures/fig11_v9_nvfp4_moe_l4fp8_light.png">
    <img src="paper/figures/fig11_v9_nvfp4_moe_l4fp8_light.png" width="100%" alt="Blackwell NVFP4 RTZ staircase, batched MoE, and Line-4 FP8 (3a+16) live GPT Pareto">
  </picture>
</p>

- **Complete Blackwell `tcgen05` FP8/FP4 ladder** (strictly normal `E4M3` scales `[2⁻⁶, 2⁸]`, 1/block): **`MXFP8` `23`b < `MXFP4` `24`b < `NVFP4` `25`b** (`p=24/25/26 → 0`); full blocks converge identically at **`29`b** (`24+5 = 25+4 = 29`); negative `NVFP4` follows `2^(p-26)·1024/1023` up to **`256.2502×` at `p=34`**.
- **Line-4 FP8 (`3α+16`, per-tensor `E4M3` for `G0_l @ B1`):** `0/33 >3%` (`max 1.0862`), live GPT `val = 5.1131` (`3/720 >3%`, `0/720 >30%`, `max 1.1303`), **`-10.5% / -11.8%` live Line 4** at `n=12k/16k` (`1.26×–1.41×` pre-q, fixed `1/65536` scale).
- **Live GPT FP8 Pareto & Hadamard anti-result:** `2.25α` 2-slice FP8 `G0` diverges at step 479 (`max 75.15`, despite `0/27` on non-rank-2 stress); full `1.5α` diverges at step 51; `1.5α/2α` FP8 `MX` spike to `max 10.3–10.6` (`325–326/720 >30%`); random orthogonal/Hadamard rotation along `n` **degrades** FP8 `MX` (`max 15.68 → 79.43` 1-slice, `0/33 → 9/33` 2-slice).
- **Hopper/Blackwell RTZ & `cuBLASLt` forensics:** FP16/BF16/TF32 share identical 25-bit per-term RTZ accumulators on SM 9.0 & 10.0 (`70` negative eigenvalues in `1024×8192` `XX^T`, fixed `3,443×/3,882×` free via FP32 row norms; clean `TF32` `-0.004955%`). On normal-range `E4M3` (unit-norm Gaussians land in subnormals `<2⁻⁶` and mask the bug as `0%`), H100 `BK=128` matches stock `cuBLASLt` to **16 digits** (`-0.050215%` vs `-9.96%` raw vs `-0.000337%` B200, **`149× / 29,549×`**).
- **Standalone 4-line fix for `Dao-AILab/gram-newton-schulz v0.1.6`** (`repro/fix_gns_noncommutativity.patch`): `659.5×` Daleckii–Krein theorem (`19/55 → 0/55` wide FP16, `25/25 → 0/25` native QuACK BF16 `>30%`).

## Verify in 5 Seconds (No GPU Needed)

```bash
python3 tests/test_cpu.py
python3 repro/repro_gns_bug.py
g++ -O3 -std=c++20 repro/verify_theorem_clean.cpp -o verify_theorem_clean && ./verify_theorem_clean
```

## Layout

```text
polar_ozaki_lite/   # Drop-in kernel.py + triton_ops.py
tests/              # Zero-GPU smoke tests
repro/              # 4-line GNS patch + CPU/FP64/C++20 theorem verifiers
benchmarks/         # All 50 raw H100/B200 JSON logs (+ NOTE.md) & 28 Modal scripts
paper/              # v9 preprint (main.pdf) & transparent light/dark figures
```

## Citation

```bibtex
@article{yigit2026polarozakilite,
  title   = {Breaking the {$6\alpha$} Barrier for {Muon}: Non-Commutativity Analysis and Single-Pass {Polar-Ozaki-Lite}},
  author  = {Kucuk, Yigit},
  year    = {2026},
  month   = {December},
  doi     = {10.5281/zenodo.25425274},
  url     = {https://yigitkucuk.com/polar-ozaki-lite/},
  note    = {Preprint (cs.NA / cs.LG), v9}
}
```
