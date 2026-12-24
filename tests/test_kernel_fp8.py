"""fp8_ds_mla kernel vs reference on the dequantized cache, plus error vs the unquantized cache."""
import sys, time, torch
sys.path.insert(0, "/port")
from sm12x_sparse_mla import sparse_mla_fwd_sm12x_fp8

torch.manual_seed(0)
dev = "cuda"


def quantize_ds_mla(kv_bf16, pow2=True):
    """[N, 576] bf16 -> [N, 656] uint8 rows (e4m3 latent, 4 fp32 tile scales, bf16 rope)."""
    n = kv_bf16.shape[0]
    lat = kv_bf16[:, :512].float().view(n, 4, 128)
    amax = lat.abs().amax(-1).clamp_min(1e-8)
    scale = amax / 448.0
    if pow2:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    q8 = (lat / scale[..., None]).to(torch.float8_e4m3fn).view(n, 512)
    rows = torch.empty(n, 656, dtype=torch.uint8, device=kv_bf16.device)
    rows[:, :512] = q8.view(torch.uint8)
    rows[:, 512:528] = scale.contiguous().view(torch.uint8).view(n, 16)
    rows[:, 528:] = kv_bf16[:, 512:].contiguous().view(torch.uint8).view(n, 128)
    deq = torch.cat([(q8.float().view(n, 4, 128) * scale[..., None]).view(n, 512).to(torch.bfloat16),
                     kv_bf16[:, 512:]], 1)
    return rows, deq


def ref(q, kv, idx, scale, lens, d_v=512):
    K = idx.shape[-1]
    pos = torch.arange(K, device=dev)[None, :]
    valid = (idx >= 0) & (idx < kv.shape[0])
    if lens is not None:
        valid &= pos < lens[:, None]
    g = kv[torch.where(valid, idx, 0).long()].float()
    s = torch.einsum("thd,tkd->thk", q.float(), g) * scale
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    lse = torch.logsumexp(s, -1)
    o = torch.einsum("thk,tkd->thd", torch.softmax(s, -1).nan_to_num(0.0), g[..., :d_v])
    empty = ~valid.any(-1)
    o[empty] = 0
    lse[empty] = float("-inf")
    return o, lse


ok = True
for (s_q, h, s_kv, K, use_lens, pages) in [(1, 8, 5000, 2048, True, False), (2, 8, 6000, 2048, True, True),
                                           (7, 8, 3000, 2048, False, True), (64, 16, 9000, 2048, False, False),
                                           (33, 8, 400, 128, True, True), (5, 64, 4000, 2048, True, False),
                                           (1, 8, 50000, 2048, False, True)]:
    n = (s_kv + 63) // 64 * 64
    q = torch.randn(s_q, h, 576, device=dev, dtype=torch.bfloat16)
    kv = (torch.randn(n, 576, device=dev) * torch.rand(n, 1, device=dev) * 3).to(torch.bfloat16)
    rows, deq = quantize_ds_mla(kv)
    if pages:
        P = rows.shape[0] // 64
        big = torch.zeros(P, 64 * 656 + 512, dtype=torch.uint8, device=dev)  # padded page stride
        big[:, :64 * 656] = rows.view(P, 64 * 656)
        cache = big[:, :64 * 656].view(P, 64, 656)
        assert cache.stride(0) == 64 * 656 + 512
    else:
        cache = rows
    idx = torch.randint(0, s_kv, (s_q, K), device=dev, dtype=torch.int32)
    idx[:, ::7] = -1
    lens = torch.randint(0, K + 1, (s_q,), device=dev, dtype=torch.int32) if use_lens else None
    if lens is not None:
        lens[0] = 0
    sc = 576 ** -0.5
    o, l = sparse_mla_fwd_sm12x_fp8(q, cache, idx, sc, topk_length=lens)
    ro, rl = ref(q, deq, idx, sc, lens)
    uo, _ = ref(q, kv, idx, sc, lens)
    e_o = ((o.float() - ro).abs().max() / ro.abs().max().clamp_min(1e-6)).item()
    fin = torch.isfinite(rl)
    e_l = (l[fin] - rl[fin]).abs().max().item() if fin.any() else 0.0
    inf_ok = torch.equal(torch.isinf(l), torch.isinf(rl))
    q_err = ((o.float() - uo).norm() / uo.norm().clamp_min(1e-9)).item()
    good = e_o < 1e-2 and e_l < 1e-3 and inf_ok
    ok &= good
    print(f"s_q={s_q:3d} h={h:2d} K={K} lens={use_lens} pages={pages}: rel max|do|={e_o:.4f} max|dlse|={e_l:.5f} "
          f"inf={inf_ok} | rel err vs unquantized {q_err:.4f} {'OK' if good else 'FAIL'}")

# one length for every row (FlashMLA mixed-batch form)
q = torch.randn(4, 8, 576, device=dev, dtype=torch.bfloat16)
kv = torch.randn(1024, 576, device=dev).to(torch.bfloat16)
rows, deq = quantize_ds_mla(kv)
idx = torch.randint(0, 1024, (4, 2048), device=dev, dtype=torch.int32)
L = torch.tensor([900], device=dev, dtype=torch.int32)
o, l = sparse_mla_fwd_sm12x_fp8(q, rows, idx, 0.04, topk_length=L)
ro, rl = ref(q, deq, idx, 0.04, L.expand(4))
good = (o.float() - ro).abs().max().item() < 2e-2
ok &= good
print("scalar topk_length:", "OK" if good else "FAIL")

for s_q in (1, 2, 8, 64, 4096):
    q = torch.randn(s_q, 8, 576, device=dev, dtype=torch.bfloat16)
    rows, _ = quantize_ds_mla(torch.randn(200000, 576, device=dev).to(torch.bfloat16))
    idx = torch.randint(0, 200000, (s_q, 2048), device=dev, dtype=torch.int32)
    for _ in range(3):
        sparse_mla_fwd_sm12x_fp8(q, rows, idx, 0.04)
    torch.cuda.synchronize(); t0 = time.time(); n = 20
    for _ in range(n):
        sparse_mla_fwd_sm12x_fp8(q, rows, idx, 0.04)
    torch.cuda.synchronize(); dt = (time.time() - t0) / n
    print(f"perf fp8 s_q={s_q:5d} h=8 K=2048: {dt*1e3:8.3f} ms")
print("FP8 KERNEL TEST:", "PASS" if ok else "FAIL")
