"""Patch the glm54 vLLM image so FLASHMLA_SPARSE runs on SM12x (GB10) with bf16 KV.

Edits are exact-string replacements; any miss aborts the image build.
"""
import pathlib
import shutil
import sys

P = pathlib.Path("/usr/local/lib/python3.14/dist-packages/vllm")
shutil.copy("/port/sm12x_sparse_mla.py", P / "v1/attention/ops/sm12x_sparse_mla.py")

f = P / "v1/attention/backends/mla/flashmla_sparse.py"
s = f.read_text()

edits = [
    # 1. Register on SM12x.
    (
        "        return capability.major in [9, 10]\n",
        "        return capability.major in [9, 10, 12]\n",
    ),
    # 2. bf16 kernel: Triton sparse MLA with LSE on SM12x (no head padding).
    (
        "        num_tokens = q.shape[0]\n"
        "        if kv_c_and_k_pe_cache.dim() == 3:\n",
        "        num_tokens = q.shape[0]\n"
        "        if current_platform.is_device_capability_family(120):\n"
        "            from vllm.v1.attention.ops.sm12x_sparse_mla import sparse_mla_fwd_sm12x\n"
        "            if kv_c_and_k_pe_cache.dim() == 3:\n"
        "                kv_c_and_k_pe_cache, _ = flat_kv_row_view(\n"
        "                    kv_c_and_k_pe_cache, kv_c_and_k_pe_cache.shape[1]\n"
        "                )\n"
        "            kv2 = kv_c_and_k_pe_cache.reshape(-1, kv_c_and_k_pe_cache.shape[-1])\n"
        "            if actual_num_heads is None:\n"
        "                actual_num_heads = q.shape[1]\n"
        "            q_act = q[:, :actual_num_heads]\n"
        "            o_act = None if out is None else out[:, :actual_num_heads]\n"
        "            if o_act is not None and o_act.stride(-1) != 1:\n"
        "                o_act = None\n"
        "            o, lse = sparse_mla_fwd_sm12x(\n"
        "                q_act, kv2, topk_indices.reshape(num_tokens, -1),\n"
        "                self.softmax_scale, d_v=self.kv_lora_rank,\n"
        "                topk_length=topk_length, out=o_act,\n"
        "            )\n"
        "            if out is not None and o_act is None:\n"
        "                out[:, :actual_num_heads].copy_(o)\n"
        "                o = out[:, :actual_num_heads]\n"
        "            return o, lse\n"
        "        if kv_c_and_k_pe_cache.dim() == 3:\n",
    ),
]
for old, new in edits:
    n = s.count(old)
    if n != 1:
        sys.exit(f"PATCH FAIL ({n} matches) in {f.name}: {old[:70]!r}")
    s = s.replace(old, new)
f.write_text(s)
print("patched", f)

# 3. modelopt_mixed checkpoints (RadixArk NVFP4) list quantized modules per physical layer under
#    "quantized_layers" (and "ignore"), with a model.language_model. prefix. Upstream only remaps
#    ignored_layers / modules_to_not_convert, so coda layers (renamed to slot = physical + (K-1)*L)
#    lose their NVFP4 entry and are built as bf16 experts (~58 GiB/rank extra at TP8 -> OOM).
f = P / "models/glm_loop/common/layout.py"
s = f.read_text()
old = "        quant_config[key] = list(dict.fromkeys(expanded))\n    config.quantization_config = quant_config\n"
new = (
    "        quant_config[key] = list(dict.fromkeys(expanded))\n"
    "    # sm12x port: also remap modelopt_mixed per-layer maps (physical -> every slot).\n"
    "    full_re = re.compile(r\"^((?:model\\.)?(?:language_model\\.)?)layers\\.(\\d+)(\\..*)?$\")\n"
    "    phys_to_slots = {}\n"
    "    for slot, source in enumerate(layout.effective_to_physical):\n"
    "        phys_to_slots.setdefault(source, []).append(slot)\n"
    "    def _slots(name):\n"
    "        m = full_re.match(name)\n"
    "        if m is None:\n"
    "            return None\n"
    "        prefix, physical, suffix = m.groups()\n"
    "        slots = phys_to_slots.get(int(physical))\n"
    "        if not slots:\n"
    "            return None  # e.g. the MTP layer: keep its entry as is\n"
    "        return [f\"{prefix}layers.{slot}{suffix or ''}\" for slot in slots]\n"
    "    ql = quant_config.get(\"quantized_layers\")\n"
    "    if isinstance(ql, dict):\n"
    "        remapped = {}\n"
    "        for name, val in ql.items():\n"
    "            names = _slots(name)\n"
    "            for n in ([name] if names is None else names):\n"
    "                remapped[n] = val\n"
    "        quant_config[\"quantized_layers\"] = remapped\n"
    "    if isinstance(quant_config.get(\"ignore\"), list):\n"
    "        out = []\n"
    "        for name in quant_config[\"ignore\"]:\n"
    "            names = _slots(name)\n"
    "            out.extend([name] if names is None else names)\n"
    "        quant_config[\"ignore\"] = list(dict.fromkeys(out))\n"
    "    config.quantization_config = quant_config\n"
)
if s.count(old) != 1:
    sys.exit(f"PATCH FAIL ({s.count(old)} matches) in layout.py")
f.write_text(s.replace(old, new))
print("patched", f)

# 4. fp8_ds_mla KV on sm12x: FlashMLA's fp8 sparse decode (flash_mla_with_kvcache) is SM90/SM100 only.
#    On GB10 every fp8 bank call (decode and, at <32 heads/rank, prefill too) goes to the Triton kernel,
#    which dequantizes the 656-byte rows in registers. Returns FlashMLA's shapes: out (1,T,H,512), lse (1,H,T).
f = P / "v1/attention/backends/mla/flashmla_sparse.py"
s = f.read_text()
old = "        # q shape: (batch, seq_len, num_heads, head_dim)\n"
new = (
    "        if current_platform.is_device_capability_family(120):\n"
    "            # sm12x port: Triton fp8_ds_mla sparse MLA (any head count, no padding)\n"
    "            from vllm.v1.attention.ops.sm12x_sparse_mla import sparse_mla_fwd_sm12x_fp8\n"
    "            assert q.size(0) == 1 and topk_indices.size(0) == 1\n"
    "            out, lse = sparse_mla_fwd_sm12x_fp8(\n"
    "                q[0], kv_c_and_k_pe_cache, topk_indices[0], self.softmax_scale,\n"
    "                topk_length=topk_length,\n"
    "            )\n"
    "            return out.unsqueeze(0), lse.transpose(0, 1).unsqueeze(0)\n"
    + old
)
if s.count(old) != 1:
    sys.exit(f"PATCH FAIL ({s.count(old)} matches) fp8 kernel anchor")
f.write_text(s.replace(old, new))
print("patched", f, "(fp8)")
