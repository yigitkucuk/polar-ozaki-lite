"""Triton kernels for prescaled two-limb Gram splitting and optional BF16 low-limb Y = G0 B1."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only import
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _split_diag_fp16_scaled_k(
        G_ptr,
        Diag_ptr,
        Oh_ptr,
        Ol_ptr,
        total,
        N,
        N2,
        S: tl.constexpr,
        BK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BK + tl.arange(0, BK)
        mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        b = idx // N2
        rem = idx - b * N2
        row = rem // N
        col = rem - row * N
        d = tl.load(Diag_ptr + b * N + row, mask=mk, other=0.0)
        v = tl.where(row == col, d, v)
        vh = v.to(tl.float16)
        vl = ((v - vh.to(tl.float32)) * S).to(tl.float16)
        tl.store(Oh_ptr + idx, vh, mask=mk)
        tl.store(Ol_ptr + idx, vl, mask=mk)

    @triton.jit
    def _split_diag_bf16l_k(
        G_ptr,
        Diag_ptr,
        Oh_ptr,
        Ol_bf_ptr,
        total,
        N,
        N2,
        BK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BK + tl.arange(0, BK)
        mk = idx < total
        v = tl.load(G_ptr + idx, mask=mk, other=0.0)
        b = idx // N2
        rem = idx - b * N2
        row = rem // N
        col = rem - row * N
        d = tl.load(Diag_ptr + b * N + row, mask=mk, other=0.0)
        v = tl.where(row == col, d, v)
        vh = v.to(tl.float16)
        vl = (v - vh.to(tl.float32)).to(tl.bfloat16)
        tl.store(Oh_ptr + idx, vh, mask=mk)
        tl.store(Ol_bf_ptr + idx, vl, mask=mk)

    @triton.jit
    def _oz2_bf16l_k(
        Ah_ptr,
        Al_bf_ptr,
        B_ptr,
        Out_ptr,
        N,
        sm,
        sk,
        sb,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GM: tl.constexpr,
    ):
        pid_b = tl.program_id(1)
        pid = tl.program_id(0)
        np_m = tl.cdiv(N, BM)
        np_n = tl.cdiv(N, BN)
        np_g = GM * np_n
        gid = pid // np_g
        first_m = gid * GM
        gm_sz = min(np_m - first_m, GM)
        pm = first_m + ((pid % np_g) % gm_sz)
        pn = (pid % np_g) // gm_sz
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        off_b = pid_b * sb
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, N, BK):
            ok = k + tl.arange(0, BK)
            ah = tl.load(Ah_ptr + off_b + om[:, None] * sm + ok[None, :] * sk)
            al = tl.load(Al_bf_ptr + off_b + om[:, None] * sm + ok[None, :] * sk)
            b = tl.load(B_ptr + off_b + ok[:, None] * sm + on[None, :] * sk)
            acc = tl.dot(ah, b, acc)
            acc = tl.dot(al, b.to(tl.bfloat16), acc)
        tl.store(Out_ptr + off_b + om[:, None] * sm + on[None, :] * sk, acc.to(tl.float16))


def split_diag_fp16_scaled(g32, diag_fp32, g0h, g0l, scale: float = 65536.0) -> None:
    """Split FP32 Gram matrix into FP16 high limb and prescaled FP16 low limb with exact FP32 diagonal."""
    total = g32.numel()
    n = g32.shape[-1]
    _split_diag_fp16_scaled_k[(triton.cdiv(total, 1024),)](
        g32, diag_fp32, g0h, g0l, total, n, n * n, S=scale, BK=1024
    )


def split_diag_bf16l(g32, diag_fp32, g0h, g0l_bf16) -> None:
    """Split FP32 Gram matrix into FP16 high limb and BF16 low limb with exact FP32 diagonal."""
    total = g32.numel()
    n = g32.shape[-1]
    _split_diag_bf16l_k[(triton.cdiv(total, 1024),)](
        g32, diag_fp32, g0h, g0l_bf16, total, n, n * n, BK=1024
    )


def oz2_bf16l_matmul(g0h, g0l_bf16, b1, out_y) -> None:
    """Compute Y = fp16(G0_h @ B1 + G0_l_bf16 @ B1) in FP32 accumulation (requires n % 128 == 0)."""
    batch, n, _ = g0h.shape
    if n % 128 != 0:
        raise ValueError(f"low_limb='bf16' requires n divisible by 128, got n={n}.")
    grid = ((n // 128) * (n // 128), batch)
    _oz2_bf16l_k[grid](
        g0h,
        g0l_bf16,
        b1,
        out_y,
        n,
        n,
        1,
        n * n,
        BM=128,
        BN=128,
        BK=64,
        GM=8,
        num_warps=8,
        num_stages=3,
    )
