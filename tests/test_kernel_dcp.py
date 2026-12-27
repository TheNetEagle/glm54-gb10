"""DCP-shaped inputs for the sm12x fp8_ds_mla kernel.

Simulates decode context parallelism: the KV of each request is spread over
dcp ranks (interleave size I), the query is gathered over the DCP group
(heads = 8 * dcp), each rank attends its local shard with the global top-k
filtered to local slots (-1 elsewhere, optionally compacted + one topk_length),
and the per-rank (out, lse) pairs are LSE-combined. The result must match
attention over the full, unsharded KV.
"""
import sys, torch
sys.path.insert(0, "/port")
from sm12x_sparse_mla import sparse_mla_fwd_sm12x_fp8
from test_kernel_fp8 import quantize_ds_mla, ref  # noqa: E402  (runs the base test too)

dev = "cuda"
torch.manual_seed(1)


def shard(idx, dcp, rank, inter, compact):
    """Global token ids -> this rank's local row ids (-1 if not local)."""
    valid = idx >= 0
    owner = (idx // inter) % dcp
    local = (idx // (inter * dcp)) * inter + idx % inter
    out = torch.where(valid & (owner == rank), local, torch.full_like(idx, -1))
    if not compact:
        return out, None
    key = (out < 0).to(torch.int8)                       # valid first, order kept
    order = torch.sort(key, dim=1, stable=True).indices
    out = torch.gather(out, 1, order)
    counts = (out >= 0).sum(1)
    return out, counts.max().to(torch.int32).view(1)


def combine(outs, lses):
    lse = torch.stack(lses)                              # [R, T, H]
    m = lse.max(0).values
    m_safe = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    w = torch.exp(lse - m_safe)                          # 0 for -inf ranks
    tot = w.sum(0)
    o = sum(w[r][..., None] * outs[r].float() for r in range(len(outs)))
    o = o / tot.clamp_min(1e-30)[..., None]
    o[tot == 0] = 0
    return o, torch.where(tot > 0, m_safe + torch.log(tot.clamp_min(1e-30)), torch.full_like(m, float("-inf")))


ok = True
for dcp, inter, s_q, s_kv, compact, pages in [(2, 1, 1, 6000, False, True), (2, 1, 9, 6000, True, True),
                                              (4, 1, 1, 9000, False, False), (4, 1, 70, 9000, True, True),
                                              (4, 64, 3, 9000, False, True), (2, 64, 40, 3000, True, False),
                                              (4, 1, 2, 300, False, True)]:
    h = 8 * dcp
    K = 2048 if s_kv > 2048 else 128
    q = torch.randn(s_q, h, 576, device=dev, dtype=torch.bfloat16)
    kv = (torch.randn(s_kv, 576, device=dev) * torch.rand(s_kv, 1, device=dev) * 3).to(torch.bfloat16)
    idx = torch.randint(0, s_kv, (s_q, K), device=dev, dtype=torch.int32)
    idx[:, ::5] = -1
    if s_q > 1:
        idx[1] = -1                                       # a token with nothing selected
    _, deq_full = quantize_ds_mla(kv)
    sc = 576 ** -0.5
    ro, rl = ref(q, deq_full, idx, sc, None)
    outs, lses = [], []
    for r in range(dcp):
        tok = torch.arange(s_kv, device=dev)
        mine = tok[((tok // inter) % dcp) == r]           # this rank's global ids, in local order
        n = (mine.numel() + 63) // 64 * 64
        local_kv = torch.zeros(n, 576, device=dev, dtype=torch.bfloat16)
        local_kv[: mine.numel()] = kv[mine]
        rows, _ = quantize_ds_mla(local_kv)
        if pages:
            P = n // 64
            big = torch.zeros(P, 64 * 656 + 256, dtype=torch.uint8, device=dev)
            big[:, : 64 * 656] = rows.view(P, 64 * 656)
            cache = big[:, : 64 * 656].view(P, 64, 656)
        else:
            cache = rows
        li, tl_ = shard(idx, dcp, r, inter, compact)
        o, l = sparse_mla_fwd_sm12x_fp8(q, cache, li, sc, topk_length=tl_)
        assert torch.isfinite(o.float()).all(), "NaN/inf in a rank's output"
        outs.append(o); lses.append(l)
    co, cl = combine(outs, lses)
    e_o = ((co - ro).abs().max() / ro.abs().max().clamp_min(1e-6)).item()
    fin = torch.isfinite(rl)
    e_l = (cl[fin] - rl[fin]).abs().max().item()
    inf_ok = torch.equal(torch.isinf(cl), torch.isinf(rl))
    good = e_o < 1e-2 and e_l < 1e-3 and inf_ok
    ok &= good
    print(f"dcp={dcp} inter={inter:2d} h={h:2d} s_q={s_q:3d} K={K} compact={compact} pages={pages}: "
          f"rel max|do|={e_o:.4f} max|dlse|={e_l:.5f} inf={inf_ok} {'OK' if good else 'FAIL'}")
print("DCP KERNEL TEST:", "PASS" if ok else "FAIL")
