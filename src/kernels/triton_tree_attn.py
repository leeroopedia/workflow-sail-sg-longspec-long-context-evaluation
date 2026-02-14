"""Triton kernel for tree-structured attention in speculative decoding.

This module implements a custom Triton kernel for computing attention with
tree-structured masks, used during tree-based speculative decoding verification.
The kernel supports grouped query attention (GQA) and returns log-sum-exp
normalizers for prefix attention merging.

Reference: LongSpec (https://github.com/sail-sg/LongSpec)
"""

import math

import torch
import triton
import triton.language as tl

__all__ = ["attention"]


def maybe_contiguous(x: torch.Tensor) -> torch.Tensor:
    """Ensure inner-most dimension is contiguous for efficient memory access."""
    return x.contiguous() if x.stride(-1) != 1 else x


def rounded_multiple(a: int, b: int) -> int:
    """Round up a to the nearest multiple of b."""
    return (a + b - 1) // b * b


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tree_mask: torch.Tensor,
    sm_scale: float = None,
    return_log_normalizer: bool = True,
):
    """Compute tree-masked attention using a custom Triton kernel.

    Performs multi-head attention with an arbitrary tree-structured mask,
    supporting grouped query attention (GQA). Used for verifying tree-structured
    speculative decoding candidates against the target model's KV cache.

    Args:
        q: Query tensor of shape (B, H, M, D).
        k: Key tensor of shape (B, Hk, N, D).
        v: Value tensor of shape (B, Hv, N, D).
        tree_mask: Boolean/float mask of shape (B, M, N) encoding tree structure.
        sm_scale: Softmax scaling factor (default: 1/sqrt(D)).
        return_log_normalizer: Whether to return log-sum-exp normalizers for
            prefix attention merging.

    Returns:
        If return_log_normalizer is True: (output, lse) where output has shape
        (B, H, M, D) and lse has shape (B, H, M).
        Otherwise: output tensor of shape (B, H, M, D).
    """
    Dq, Dk, Dv = q.shape[-1], k.shape[-1], v.shape[-1]
    assert Dq == Dk == Dv, "feature size of q, k, v should be equal"
    assert Dk in {16, 32, 64, 128}

    B, H, M, D = q.shape
    N = k.shape[2]
    Hk, Hv = k.shape[1], v.shape[1]
    assert Hk == Hv, "num of heads in k and v should be equal"
    assert H % Hk == 0, "number of heads in q must be a multiple of that in k & v"
    num_groups = H // Hk

    P_SEQ = N - M
    larger_m = M > N

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    q, k, v = maybe_contiguous(q), maybe_contiguous(k), maybe_contiguous(v)

    device = torch.cuda.device_of(q)

    with torch.cuda.device(device):
        seed, offset = 0, 0

        config = get_fwd_config(B, H, M, N, D, causal=True)
        BLOCK_M, BLOCK_N, num_stages, num_warps = config

        divisible_m = M % BLOCK_M == 0
        divisible_n = N % BLOCK_N == 0
        grid = (triton.cdiv(M, BLOCK_M), H, B)
        o = torch.empty_like(q)
        L = torch.empty((B, H, M), device=q.device, dtype=torch.float32)
        _fwd_kernel[grid](
            q, k, v, tree_mask, sm_scale,
            seed, offset,
            L, o,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            tree_mask.stride(0), tree_mask.stride(1), tree_mask.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            B, H, M, N, P_SEQ, num_groups,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=D, LARGER_M=larger_m,
            DIVISIBLE_M=divisible_m, DIVISIBLE_N=divisible_n,
            num_warps=num_warps, num_stages=num_stages,
        )

    if return_log_normalizer:
        return (o, L)
    return o


def get_fwd_config(B: int, H: int, M: int, N: int, D: int, causal: bool):
    """Select optimal Triton kernel configuration based on GPU architecture.

    Args:
        B: Batch size.
        H: Number of heads.
        M: Query sequence length.
        N: Key/value sequence length.
        D: Head dimension.
        causal: Whether causal masking is applied.

    Returns:
        Tuple of (BLOCK_M, BLOCK_N, num_stages, num_warps).
    """
    if torch.cuda.get_device_capability() == (8, 0):
        if not causal:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 64, 3, 4
            else:
                if M <= 1024:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 3, 4
                else:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 128, 3, 8
        else:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 64, 4, 4
            else:
                if M <= 1024:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 2, 4
                else:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 128, 3, 8
    elif torch.cuda.get_device_capability() == (8, 6):
        if not causal:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 64, 3, 4
            else:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 2, 4
        else:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 64, 64, 3, 4
            else:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 2, 4
    else:
        BLOCK_M, BLOCK_N, num_stages, num_warps = 32, 32, 1, 4
    return (BLOCK_M, BLOCK_N, num_stages, num_warps)


@triton.jit
def _fwd_kernel(
    Q, K, V, MASK, sm_scale,
    seed,
    offset,
    L, O,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_maskz, stride_maskm, stride_maskn,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, M, N, P_SEQ,
    num_groups,
    BLOCK_M: tl.constexpr, BLOCK_DMODEL: tl.constexpr, BLOCK_N: tl.constexpr,
    LARGER_M: tl.constexpr,
    DIVISIBLE_M: tl.constexpr, DIVISIBLE_N: tl.constexpr,
):
    input_dtype = Q.dtype.element_ty
    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)

    log2e: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * log2e

    off_hk = off_h // num_groups
    Q += off_z * stride_qz + off_h * stride_qh
    K += off_z * stride_kz + off_hk * stride_kh
    V += off_z * stride_vz + off_hk * stride_vh
    O += off_z * stride_oz + off_h * stride_oh
    MASK += off_z * stride_maskz
    L += (off_z * H + off_h) * M

    offs_m_base = tl.arange(0, BLOCK_M)
    offs_m = start_m * BLOCK_M + offs_m_base
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_DMODEL)

    q_ptrs = Q + (offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk)
    o_ptrs = O + (offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok)
    l_ptrs = L + offs_m

    m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    if DIVISIBLE_M:
        q = tl.load(q_ptrs, cache_modifier=".cg")
    else:
        mask_m = offs_m < M
        q = tl.load(q_ptrs, mask=mask_m[:, None], cache_modifier=".cg")

    if BLOCK_DMODEL < 128:
        I = tl.where(
            offs_k[:, None] == offs_k,
            tl.full((BLOCK_DMODEL, BLOCK_DMODEL), 1.0, dtype=input_dtype),
            tl.full((BLOCK_DMODEL, BLOCK_DMODEL), 0.0, dtype=input_dtype),
        )
        q = tl.dot(q, I).to(input_dtype)

    hi = tl.minimum(N, P_SEQ + (start_m + 1) * BLOCK_M)
    if LARGER_M:
        hi = tl.maximum(0, hi)

    offs_n_init = offs_n_base
    k_ptrs = K + (offs_k[:, None] * stride_vk + offs_n_init[None, :] * stride_vn)
    v_ptrs = V + (offs_n_init[:, None] * stride_kn + offs_k[None, :] * stride_kk)
    mask_ptrs = MASK + (offs_m[:, None] * stride_maskm + offs_n_init[None, :] * stride_maskn)

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + offs_n_base

        if DIVISIBLE_N:
            k = tl.load(k_ptrs, cache_modifier=".cg")
            v = tl.load(v_ptrs, cache_modifier=".cg")
            tree_mask = tl.load(mask_ptrs, cache_modifier=".cg")
        else:
            mask_n = offs_n < N
            k = tl.load(k_ptrs, mask=mask_n[None, :], cache_modifier=".cg")
            v = tl.load(v_ptrs, mask=mask_n[:, None], cache_modifier=".cg")
            tree_mask = tl.load(mask_ptrs, mask=(mask_m[:, None] | mask_n[None, :]), cache_modifier=".cg")

        s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        s += tl.dot(q, k)
        tree_mask = tl.where(tree_mask, 0, float("-inf"))
        s += tree_mask
        if not DIVISIBLE_N:
            s = tl.where(mask_n[None, :], s, float("-inf"))
        causal_mask = (P_SEQ + offs_m[:, None]) >= offs_n[None, :]
        s = tl.where(causal_mask, s, float("-inf"))

        m_i_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2((m_i - m_i_new) * qk_scale)
        p = tl.math.exp2(s * qk_scale - m_i_new[:, None] * qk_scale)
        p_sum = tl.sum(p, 1)

        acc *= alpha[:, None]
        acc += tl.dot(p.to(input_dtype), v)

        l_i = l_i * alpha + p_sum
        m_i = m_i_new

        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn
        mask_ptrs += BLOCK_N * stride_maskn

    if LARGER_M:
        is_empty_line = (offs_m + P_SEQ) < 0
        acc = tl.where(is_empty_line[:, None], 0.0, acc * (1.0 / l_i[:, None]))
        l = tl.where(is_empty_line, float("-inf"), m_i * sm_scale + tl.log(l_i))
    else:
        acc = acc * (1.0 / l_i[:, None])
        l = m_i * sm_scale + tl.log(l_i)

    if DIVISIBLE_M:
        tl.store(l_ptrs, l, cache_modifier=".cg")
        tl.store(o_ptrs, acc.to(input_dtype), cache_modifier=".cg")
    else:
        tl.store(l_ptrs, l, mask=mask_m, cache_modifier=".cg")
        tl.store(o_ptrs, acc.to(input_dtype), mask=mask_m[:, None], cache_modifier=".cg")
