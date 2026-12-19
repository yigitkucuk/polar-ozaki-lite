# polar-ozaki-lite

Single-pass **`(3α + 17)n³`** Muon polar orthogonalization for NVIDIA H100 (SM 9.0) and B200 (SM 10.0), breaking the `6αn³` rectangular floor of Gram Newton–Schulz (GNS / Dion3) and Polar Switch (`PS3-55`).

> Paper: *"Breaking the 6α Barrier for Muon: Non-Commutativity Analysis and Single-Pass Polar-Ozaki-Lite"* — [`paper/main.pdf`](paper/main.pdf)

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
```

```python
import torch
from polar_ozaki_lite import polar_ozaki_lite, Workspace

x = torch.randn(4096, 16384, device="cuda", dtype=torch.bfloat16)

# Drop-in BF16-in / BF16-out (or FP16; auto-transposes tall matrices; supports 3D MoE batches [E, n, m])
y = polar_ozaki_lite(x)

# Zero-overshoot preset (0/2,016 live GPT >3%; requires min(shape) % 128 == 0)
y = polar_ozaki_lite(x, circuit="ps3_64", low_limb="bf16")

# Zero-allocation / CUDA Graph usage
ws = Workspace.allocate(batch=1, n=4096, circuit="ps3_55", low_limb="fp16_scaled", device="cuda")
out = torch.empty_like(x)
polar_ozaki_lite(x, workspace=ws, out=out)
```

*(Pinned H100/B200 benchmark environment: `torch==2.14.0+cu130`, `quack-kernels==0.6.5`, `nvidia-cutlass-dsl==4.8.0`, `triton==3.9.0` installed with `--no-deps`.)*

## Key Results (H100 & B200, CUDA Graphs)

| Workload | Baseline | Polar-Ozaki-Lite | Speedup |
|---|---:|---:|---:|
| B200 FP16 `4096×131072` (`α=32`) | PE `34.25 ms` / PS3 `11.05 ms` | **`6.19 ms`** | **`5.53×` PE / `1.78×` PS3** |
| H100 FP16 `4096×131072` (`α=32`) | PE `67.14 ms` / PS3 `22.93 ms` | **`12.75 ms`** | **`5.27×` PE / `1.80×` PS3** |
| B200 BF16-IO `4096×131072` (live cast) | PE `31.84 ms` | **`6.12 ms`** | **`5.20×` PE** (`0/220` vs `55/55 >3%`) |
| B200 Mega `12288×98304` (1.21B params) | PE `234.69 ms` / PS3 `81.95 ms` | **`57.97 ms`** | **`4.05×` PE / `1.41×` PS3** |
| B200 Batched MoE `[32, 1024, 16384]` | PE `10.01 ms` / PS3 `3.71 ms` | **`2.50 ms`** | **`4.00×` PE / `1.49×` PS3** |
| Live FineWeb GPT (`w=50`, `2,016` audits) | `S=1`: `352/2,016 >3%` | `S=2¹⁶`: `4/2,016` · `PS3_64+BF16L`: **`0/2,016`** | **`-98.9%` / `-100.0%`** |

- **42/42** native CuTeDSL wins at `α ≥ 2.57` up to `n=8192, α=32` (**46/46** vs `FIX1`, **30/30** BF16-IO, **6/6** batched MoE).
- **Memory:** `+2n²` in-place (`+16/+64/256 MiB` at `n=2k/4k/8k`; `+1n²` with `ps2_64`). Out-of-place callers **save `(α−2)n²`** (`805 MB` at `8192×65536`).
- **Scope:** Accelerates Muon's orthogonalization kernel (orthogonal to Dion3's multi-GPU comms). `100B+` token pretraining runs remain future work.

## Also Included

- **Standalone 4-line fix for `Dao-AILab/gram-newton-schulz v0.1.6`** (`repro/fix_gns_noncommutativity.patch`): fixes the `659.5×` Daleckii–Krein non-commutativity and triangle-mirroring defect (`19/55 → 0/55` wide FP16, `25/25 → 0/25` native QuACK BF16 `>30%`).
- **Hopper/Blackwell Tensor Core forensics:** exact 25-bit RTZ law on FP16/BF16/TF32 (fixed `3,443×/3,882×` free via FP32 row norms), H100 `cuBLASLt` `K=128` FP8 promotion (16-digit match vs B200 `tcgen05` `149×/29,549×` cleaner), and Blackwell's FP8/FP4 ladder (`MXFP8` `23`b `<` `MXFP4` `24`b `<` `NVFP4` `25`b; full blocks `29`b; `NVFP4` `256.25×` at `p=34`).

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
benchmarks/         # All 50 raw H100/B200 JSON logs (+ NOTE.md) & Modal scripts
paper/              # v9 preprint (main.pdf) & README figures
```

## Citation

```bibtex
@misc{kucuk2026polarozakilite,
  title  = {Breaking the $6\alpha$ Barrier for Muon: Non-Commutativity Analysis and Single-Pass Polar-Ozaki-Lite},
  author = {Kucuk, Yigit},
  year   = {2026},
  note   = {Preprint}
}
```
