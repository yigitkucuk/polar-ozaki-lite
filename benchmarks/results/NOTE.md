# Notes on Raw JSON Logs

- `exp_m21_ps2_64_bf16pe_b200.json`: only the `PS2_64` / `PS2_55` circuit accuracy results are used in the paper; its BF16 timing block had an uninitialized `X_fp` buffer and was discarded and cleanly re-run in `exp_m21b_bf16pe_clean_b200.json` (with live `BF16->FP16` cast and verified `sqrt(n)` output norms).
- `exp_m22_complete_silicon_b200.json`: `nvfp4_probe` hit the `E4M3` scale subnormal floor (`2^-9`) at `p=20`; resolved cleanly up to `p=34` using strictly normal `E4M3` scales `[2^-6, 2^8]` in `exp_m26_nvfp4_moe_b200.json`.
- `exp_m14_fp8_15alpha_b200.py` (omitted from JSONs) had a shape-transpose bug and was superseded by `exp_m14b_fp8_slices_b200.json`.
