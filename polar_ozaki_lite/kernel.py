"""Drop-in single-pass (3a+17)n^3 Polar-Ozaki-Lite polar orthogonalization for Muon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .triton_ops import oz2_bf16l_matmul, split_diag_bf16l, split_diag_fp16_scaled

_CIRCUIT_NAMES = ("ps3_55", "ps3_64", "ps2_64")
_LOW_LIMBS = ("fp16_scaled", "bf16")


def _load_cuda_deps():
    try:
        import torch
        from polar_switch import coefficients as psc
        from polar_switch.gemm_symmetric_fused import gemm_symmetric_fused_out
        from quack.gemm_interface import gemm, gemm_add, gemm_symmetric
    except ImportError as exc:
        raise ImportError(
            "Polar-Ozaki-Lite GPU execution requires the [cuda] stack "
            "(torch, triton==3.9.0, quack-kernels==0.6.5, nvidia-cutlass-dsl==4.8.0, polar-switch). "
            "Install with: pip install -e '.[cuda]'"
        ) from exc
    return torch, psc, gemm_symmetric_fused_out, gemm_symmetric, gemm, gemm_add


def _get_circuit(psc: Any, name: str):
    if name == "ps3_55":
        return psc.PS3_55
    if name == "ps3_64":
        return psc.PS3_64
    if name == "ps2_64":
        return psc.PS2_64
    raise ValueError(f"Unknown circuit {name!r}; expected one of {_CIRCUIT_NAMES}.")


def _circuit_num_bufs(steps) -> int:
    return max(max(dst, src, add) for dst, src, add, *_ in steps) + 1


def _validate_options(circuit: str, low_limb: str, prescale: float) -> None:
    if circuit not in _CIRCUIT_NAMES:
        raise ValueError(f"Unknown circuit {circuit!r}; expected one of {_CIRCUIT_NAMES}.")
    if low_limb not in _LOW_LIMBS:
        raise ValueError(f"Unknown low_limb {low_limb!r}; expected one of {_LOW_LIMBS}.")
    if prescale <= 0.0:
        raise ValueError(f"prescale must be positive, got {prescale}.")


@dataclass
class Workspace:
    """Reusable square buffers for zero-allocation calls and CUDA Graph capture."""

    batch: int
    n: int
    low_limb: str
    num_bufs: int
    g32: Any
    g0h: Any
    g0l: Any
    y: Any
    w1: list[Any]
    w2: list[Any]

    @classmethod
    def allocate(
        cls,
        batch: int,
        n: int,
        *,
        circuit: str = "ps3_55",
        low_limb: str = "fp16_scaled",
        device: str = "cuda",
    ) -> "Workspace":
        """Allocate square workspace buffers once for repeated (batch, n) calls."""
        _validate_options(circuit, low_limb, 1.0)
        torch, psc, *_ = _load_cuda_deps()
        circ = _get_circuit(psc, circuit)
        nb = max(_circuit_num_bufs(circ[0][1]), _circuit_num_bufs(circ[1][1]))
        l_dt = torch.float16 if low_limb == "fp16_scaled" else torch.bfloat16
        return cls(
            batch=batch,
            n=n,
            low_limb=low_limb,
            num_bufs=nb,
            g32=torch.empty((batch, n, n), device=device, dtype=torch.float32),
            g0h=torch.empty((batch, n, n), device=device, dtype=torch.float16),
            g0l=torch.empty((batch, n, n), device=device, dtype=l_dt),
            y=torch.empty((batch, n, n), device=device, dtype=torch.float16),
            w1=[torch.empty((batch, n, n), device=device, dtype=torch.float16) for _ in range(nb)],
            w2=[torch.empty((batch, n, n), device=device, dtype=torch.float16) for _ in range(nb)],
        )


def polar_ozaki_lite(
    x,
    *,
    circuit: str = "ps3_55",
    low_limb: str = "fp16_scaled",
    prescale: float = 65536.0,
    out=None,
    out_dtype=None,
    eps: float = 1e-7,
    workspace: Workspace | None = None,
):
    """Approximate the matrix polar factor U V^T of a 2D (n, m) or 3D (E, n, m) matrix.

    Runs in a single rectangular pass: (3*alpha + 17)*n^3 FLOPs (alpha = max(m/n, n/m)),
    preserving orientation automatically for tall matrices (m < n) and supporting native
    BF16-in / BF16-out execution via QuACK's fused output epilogue.

    Recommended presets:
      - Speed default:  circuit="ps3_55", low_limb="fp16_scaled", prescale=65536.0
      - Zero-overshoot: circuit="ps3_64", low_limb="bf16"   (0/2,016 live GPT >3%, requires n % 128 == 0)
      - 2-buffer VRAM:  circuit="ps2_64", low_limb="fp16_scaled", prescale=65536.0
    """
    _validate_options(circuit, low_limb, prescale)
    torch, psc, gemm_sym_fused, gemm_sym, gemm, gemm_add = _load_cuda_deps()

    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (n, m) or 3D (E, n, m) tensor, got shape {tuple(x.shape)}.")
    if not x.is_cuda:
        raise ValueError("polar_ozaki_lite requires a CUDA tensor (Hopper SM 9.0 or Blackwell SM 10.0).")

    was_2d = x.ndim == 2
    x3 = x.unsqueeze(0) if was_2d else x
    tall = x3.size(-2) > x3.size(-1)
    x0 = (x3.mT if tall else x3).contiguous()
    batch, n, m = x0.shape

    if low_limb == "bf16" and n % 128 != 0:
        raise ValueError(f"low_limb='bf16' requires min(shape) divisible by 128, got {n}.")

    # Normalize in FP32 and retain exact row-squared norms for the O(nm) RTZ diagonal fix.
    xf = x0.float()
    row_sq = (xf * xf).sum(dim=-1)
    frob_sq = row_sq.sum(dim=-1, keepdim=True)
    inv = 1.0 / (torch.sqrt(frob_sq) + eps)
    diag_fp32 = (row_sq * (inv * inv)).contiguous()
    xn = (xf * inv.unsqueeze(-1)).to(torch.float16).contiguous()

    circ = _get_circuit(psc, circuit)
    need_bufs = max(_circuit_num_bufs(circ[0][1]), _circuit_num_bufs(circ[1][1]))
    if workspace is None:
        ws = Workspace.allocate(batch, n, circuit=circuit, low_limb=low_limb, device=x.device)
    else:
        if (workspace.batch, workspace.n, workspace.low_limb) != (batch, n, low_limb) or workspace.num_bufs < need_bufs:
            raise ValueError(
                f"Workspace mismatch: got (batch={workspace.batch}, n={workspace.n}, low_limb={workspace.low_limb!r}, "
                f"bufs={workspace.num_bufs}), need ({batch}, {n}, {low_limb!r}, >= {need_bufs})."
            )
        ws = workspace

    g32, g0h, g0l, y, w1, w2 = ws.g32, ws.g0h, ws.g0l, ws.y, ws.w1, ws.w2

    # Line 2: G0 = X X^T (FP32 accum) -> split into G0_h (FP16) and G0_l (prescaled FP16 or BF16), exact FP32 diag.
    gemm_sym(xn, xn.mT, out=g32)
    if low_limb == "fp16_scaled":
        split_diag_fp16_scaled(g32, diag_fp32, g0h, g0l, scale=prescale)
    else:
        split_diag_bf16l(g32, diag_fp32, g0h, g0l)

    # Line 3: B1 = C1(G0_h) via native CuTeDSL fused symmetric squarings.
    w0_written = False
    for dst, src, add, a, b, c in circ[0][1]:
        st = g0h if (src == 0 and not w0_written) else w1[src]
        at = g0h if (add == 0 and not w0_written) else w1[add]
        gemm_sym_fused(st, st, w1[dst], C=at, alpha=float(a), beta=float(b), diag=float(c))
        if dst == 0:
            w0_written = True
    b1 = w1[circ[0][1][-1][0]]

    # Line 4: Y = (G0_h + G0_l) B1 in FP32 accumulation (non-symmetric per Theorem 1).
    if low_limb == "fp16_scaled":
        gemm(g0h, b1, out=g32, tuned=False)
        gemm_add(g0l, b1, C=g32, alpha=1.0 / prescale, beta=1.0, out=y, tuned=False)
    else:
        oz2_bf16l_matmul(g0h, g0l, b1, y)

    # Line 5: G1 = sym_L(B1 Y).
    gemm_sym(b1, y, out=w2[0])

    # Line 6: B2 = C2(G1).
    for dst, src, add, a, b, c in circ[1][1]:
        gemm_sym_fused(w2[src], w2[src], w2[dst], C=w2[add], alpha=float(a), beta=float(b), diag=float(c))
    b2 = w2[circ[1][1][-1][0]]

    # Line 7: M = B2 @ B1 (exact left-aligned non-symmetric order per Theorem 1).
    gemm(b2, b1, out=g0h, tuned=False)

    # Line 8: M @ X (single rectangular apply; optional fused FP16 -> BF16 epilogue).
    target_dt = out_dtype if out_dtype is not None else x.dtype
    if out is not None and not tall:
        out_buf = out.unsqueeze(0) if was_2d else out
        gemm(g0h, xn, out=out_buf, tuned=False)
        return out

    if target_dt == torch.float16:
        res = gemm(g0h, xn, tuned=False)
    elif target_dt == torch.bfloat16:
        out_buf = torch.empty((batch, n, m), device=x.device, dtype=torch.bfloat16)
        gemm(g0h, xn, out=out_buf, tuned=False)
        res = out_buf
    else:
        res = gemm(g0h, xn, tuned=False).to(target_dt)

    if tall:
        res = res.mT
    if was_2d:
        res = res.squeeze(0)
    if out is not None:
        out.copy_(res)
        return out
    return res
