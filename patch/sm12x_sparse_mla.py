# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA attention with LSE for SM12x (GB10 / RTX Blackwell).

Drop-in for FlashMLA's `flash_mla_sparse_fwd` on GPUs it was not built for.
MQA layout: one latent KV row of width d_qk (= kv_lora_rank + rope dim) is
shared by every query head; values are the first d_v columns of that row.

    out[t, h] = softmax_j(scale * q[t, h] . kv[idx[t, j]]) @ kv[idx[t, j], :d_v]
    lse[t, h] = natural-log logsumexp of the scaled scores

Index j of token t is used only if j < topk_length[t] (when given) and
0 <= idx[t, j] < s_kv. Rows with no valid index return out = 0, lse = -inf
(the identity of merge_attn_states).
"""

import torch

from vllm.triton_utils import tl, triton

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


@triton.jit
def _sparse_mla_fwd_kernel(
    Q, KV, IDX, LENS, OUT, LSE, PACC, PML,
    s_kv, num_heads, topk, sm_scale_log2, per_split,
    stride_qt, stride_qh,
    stride_kv,
    stride_it,
    stride_ot, stride_oh,
    stride_lt, stride_lh,
    HAS_LENS: tl.constexpr,
    D_V: tl.constexpr,
    D_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    sp = tl.program_id(2)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < num_heads
    offs_v = tl.arange(0, D_V)
    offs_r = tl.arange(0, D_R)

    q_base = Q + t.to(tl.int64) * stride_qt + offs_h[:, None] * stride_qh
    q_n = tl.load(q_base + offs_v[None, :], mask=mask_h[:, None], other=0.0)
    q_r = tl.load(q_base + D_V + offs_r[None, :], mask=mask_h[:, None], other=0.0)

    k_end = topk
    if HAS_LENS:
        k_end = tl.minimum(tl.load(LENS + t), topk)

    m_i = tl.full([BLOCK_H], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, D_V], tl.float32)

    k_lo = sp * per_split
    k_hi = tl.minimum(k_lo + per_split, k_end)
    idx_base = IDX + t.to(tl.int64) * stride_it
    for k0 in range(k_lo, k_hi, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        in_range = offs_k < k_hi
        rows = tl.load(idx_base + offs_k, mask=in_range, other=-1)
        valid = in_range & (rows >= 0) & (rows < s_kv)
        rows = tl.where(valid, rows, 0).to(tl.int64)
        kv_ptr = KV + rows[:, None] * stride_kv
        kv_n = tl.load(kv_ptr + offs_v[None, :], mask=valid[:, None], other=0.0)
        kv_r = tl.load(kv_ptr + D_V + offs_r[None, :], mask=valid[:, None], other=0.0)

        s = tl.dot(q_n, tl.trans(kv_n))
        s = tl.dot(q_r, tl.trans(kv_r), s)
        s = s * sm_scale_log2
        s = tl.where(valid[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kv_n.dtype), kv_n, acc)
        m_i = m_new

    if NUM_SPLITS > 1:
        # partial: unnormalized acc + (m, l) in the log2 domain; combined below
        row = (t.to(tl.int64) * num_heads + offs_h) * NUM_SPLITS + sp
        tl.store(PACC + row[:, None] * D_V + offs_v[None, :], acc, mask=mask_h[:, None])
        tl.store(PML + row * 2, m_i, mask=mask_h)
        tl.store(PML + row * 2 + 1, l_i, mask=mask_h)
        return

    has = l_i > 0.0
    l_div = tl.where(has, l_i, 1.0)
    o = acc / l_div[:, None]
    o = tl.where(has[:, None], o, 0.0)
    lse = tl.where(has, (m_i + tl.log2(l_div)) * 0.6931471805599453, float("-inf"))

    o_ptr = OUT + t.to(tl.int64) * stride_ot + offs_h[:, None] * stride_oh + offs_v[None, :]
    tl.store(o_ptr, o.to(OUT.dtype.element_ty), mask=mask_h[:, None])
    tl.store(LSE + t.to(tl.int64) * stride_lt + offs_h * stride_lh, lse, mask=mask_h)


@triton.jit
def _sparse_mla_combine_kernel(
    PACC, PML, OUT, LSE,
    num_heads,
    stride_ot, stride_oh,
    stride_lt, stride_lh,
    D_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_P2: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, SPLITS_P2)
    mask_s = offs_s < NUM_SPLITS
    row0 = (t.to(tl.int64) * num_heads + h) * NUM_SPLITS
    m = tl.load(PML + (row0 + offs_s) * 2, mask=mask_s, other=float("-inf"))
    l = tl.load(PML + (row0 + offs_s) * 2 + 1, mask=mask_s, other=0.0)
    m_max = tl.max(m, 0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.where(l > 0.0, tl.exp2(m - m_safe), 0.0)
    l_tot = tl.sum(l * w, 0)
    offs_v = tl.arange(0, D_V)
    acc = tl.load(PACC + (row0 + offs_s)[:, None] * D_V + offs_v[None, :], mask=mask_s[:, None], other=0.0)
    o = tl.sum(acc * w[:, None], 0)
    has = l_tot > 0.0
    l_div = tl.where(has, l_tot, 1.0)
    o = tl.where(has, o / l_div, 0.0)
    lse = tl.where(has, (m_safe + tl.log2(l_div)) * 0.6931471805599453, float("-inf"))
    tl.store(OUT + t.to(tl.int64) * stride_ot + h * stride_oh + offs_v, o.to(OUT.dtype.element_ty))
    tl.store(LSE + t.to(tl.int64) * stride_lt + h * stride_lh, lse)


def _num_splits(programs: int, n_chunks: int) -> int:
    """Split the top-k range across CTAs when the grid is too small to fill
    the GPU (decode / MTP verify: a handful of tokens x 1 head block)."""
    target = 2 * _num_sms()
    if programs >= target // 2:
        return 1
    return max(1, min(32, n_chunks, -(-target // programs)))


_SMS = None


def _num_sms() -> int:
    global _SMS
    if _SMS is None:
        _SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _SMS


def sparse_mla_fwd_sm12x(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q [s_q, h, d_qk] bf16; kv [s_kv, d_qk] or [s_kv, 1, d_qk];
    indices [s_q, topk] or [s_q, 1, topk] int32; returns (out [s_q, h, d_v],
    lse [s_q, h] float32, natural log)."""
    s_q, num_heads, d_qk = q.shape
    if kv.dim() == 3:
        assert kv.shape[1] == 1
        kv = kv[:, 0]
    if indices.dim() == 3:
        assert indices.shape[1] == 1
        indices = indices[:, 0]
    assert q.stride(-1) == 1 and kv.stride(-1) == 1 and indices.stride(-1) == 1
    d_r = d_qk - d_v
    assert d_r in (0, 64), f"unsupported d_qk={d_qk}"
    if out is None:
        out = q.new_empty((s_q, num_heads, d_v))
    assert out.stride(-1) == 1
    lse = torch.empty((s_q, num_heads), dtype=torch.float32, device=q.device)
    if s_q == 0:
        return out, lse
    if d_r == 0:
        # NoPE: pad a zero rope slot so the kernel keeps one shape.
        raise NotImplementedError("NoPE (d_qk == d_v) not ported yet")
    topk = indices.shape[-1]
    block_h = 16  # 32 exceeds GB10 shared memory (101 KB)
    block_k = 32
    hblocks = triton.cdiv(num_heads, block_h)
    n_chunks = triton.cdiv(topk, block_k)
    splits = _num_splits(s_q * hblocks, n_chunks)
    per_split = triton.cdiv(n_chunks, splits) * block_k
    splits = triton.cdiv(topk, per_split)
    lens = topk_length if topk_length is not None else indices
    if splits > 1:
        pacc = torch.empty((s_q * num_heads * splits, d_v), dtype=torch.float32, device=q.device)
        pml = torch.empty((s_q * num_heads * splits, 2), dtype=torch.float32, device=q.device)
    else:
        pacc = pml = lse
    _sparse_mla_fwd_kernel[(s_q, hblocks, splits)](
        q, kv, indices, lens, out, lse, pacc, pml,
        kv.shape[0], num_heads, topk, sm_scale * _LOG2E, per_split,
        q.stride(0), q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0), out.stride(1),
        lse.stride(0), lse.stride(1),
        HAS_LENS=topk_length is not None,
        D_V=d_v, D_R=d_r,
        BLOCK_H=block_h, BLOCK_K=block_k, NUM_SPLITS=splits,
        num_warps=4, num_stages=1,
    )
    if splits > 1:
        _sparse_mla_combine_kernel[(s_q, num_heads)](
            pacc, pml, out, lse, num_heads,
            out.stride(0), out.stride(1), lse.stride(0), lse.stride(1),
            D_V=d_v, NUM_SPLITS=splits, SPLITS_P2=triton.next_power_of_2(splits),
            num_warps=4,
        )
    return out, lse
