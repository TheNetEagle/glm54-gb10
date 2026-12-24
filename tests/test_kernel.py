import sys, time, torch
sys.path.insert(0, "/port")
from sm12x_sparse_mla import sparse_mla_fwd_sm12x

torch.manual_seed(0)
dev = "cuda"
print("device", torch.cuda.get_device_name(), torch.cuda.get_device_capability())


def ref(q, kv, idx, scale, lens, d_v=512):
    s_q, h, d = q.shape
    K = idx.shape[-1]
    pos = torch.arange(K, device=dev)[None, :]
    valid = (idx >= 0) & (idx < kv.shape[0])
    if lens is not None:
        valid &= pos < lens[:, None]
    safe = torch.where(valid, idx, 0).long()
    g = kv[safe].float()  # [s_q, K, d]
    s = torch.einsum("thd,tkd->thk", q.float(), g) * scale
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.softmax(s, -1).nan_to_num(0.0)
    o = torch.einsum("thk,tkd->thd", p, g[..., :d_v])
    empty = ~valid.any(-1)
    o[empty] = 0
    lse[empty] = float("-inf")
    return o, lse


ok = True
for (s_q, h, s_kv, K, use_lens) in [(1, 8, 5000, 2048, True), (7, 8, 3000, 2048, True),
                                    (64, 16, 9000, 2048, False), (33, 8, 400, 128, True),
                                    (5, 64, 4000, 2048, True), (3, 8, 100, 128, True),
                                    (1, 8, 50000, 2048, False), (2, 8, 6000, 2048, True), (4, 8, 300, 2048, True)]:
    q = torch.randn(s_q, h, 576, device=dev, dtype=torch.bfloat16)
    kv = torch.randn(s_kv, 1, 576, device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, s_kv, (s_q, 1, K), device=dev, dtype=torch.int32)
    idx[:, :, ::7] = -1
    lens = torch.randint(0, K + 1, (s_q,), device=dev, dtype=torch.int32) if use_lens else None
    if lens is not None:
        lens[0] = 0  # one empty row
    scale = 576 ** -0.5
    o, l = sparse_mla_fwd_sm12x(q, kv, idx, scale, topk_length=lens)
    ro, rl = ref(q, kv[:, 0], idx[:, 0], scale, lens)
    err_o = (o.float() - ro).abs().max().item()
    fin = torch.isfinite(rl)
    err_l = (l[fin] - rl[fin]).abs().max().item() if fin.any() else 0.0
    inf_ok = torch.equal(torch.isinf(l), torch.isinf(rl))
    good = err_o < 2e-2 and err_l < 1e-3 and inf_ok
    ok &= good
    print(f"s_q={s_q:3d} h={h:2d} K={K} lens={use_lens}: max|do|={err_o:.4f} max|dlse|={err_l:.5f} inf_match={inf_ok} {'OK' if good else 'FAIL'}")

# perf: decode-like and prefill-like at TP8 (8 heads/rank)
for s_q in (1, 2, 8, 64, 4096):
    q = torch.randn(s_q, 8, 576, device=dev, dtype=torch.bfloat16)
    kv = torch.randn(200000, 576, device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, 200000, (s_q, 2048), device=dev, dtype=torch.int32)
    for _ in range(3):
        sparse_mla_fwd_sm12x(q, kv, idx, 0.04)
    torch.cuda.synchronize(); t0 = time.time(); n = 20
    for _ in range(n):
        sparse_mla_fwd_sm12x(q, kv, idx, 0.04)
    torch.cuda.synchronize(); dt = (time.time() - t0) / n
    gb = s_q * 2048 * 576 * 2 / 1e9
    print(f"perf s_q={s_q:5d} h=8 K=2048: {dt*1e3:8.3f} ms  ({gb/dt:6.1f} GB/s gathered)")
print("KERNEL TEST:", "PASS" if ok else "FAIL")
