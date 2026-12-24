# GLM-5.4 on DGX Spark (GB10 / sm_121)

Running [`zai-org/GLM-5.4`](https://huggingface.co/zai-org/GLM-5.4) (754B total / 32B active, `glm_loop`) on
**8× DGX Spark** with tensor parallelism 8, using the [`RadixArk/GLM-5.4-NVFP4`](https://huggingface.co/RadixArk/GLM-5.4-NVFP4)
checkpoint (435 GiB) and vLLM's official day-0 image `vllm/vllm-openai:glm54-arm64-cu132`.

Discussion: [NVIDIA Developer Forums thread](https://forums.developer.nvidia.com/t/glm-5-4-nvfp4-running-on-8x-dgx-spark-19-20-tok-s-patches-recipe/393484)
· upstream bug report on [vllm-project/vllm#77220](https://github.com/vllm-project/vllm/pull/77220#issuecomment-8030889119).

Out of the box the official image does not run GLM-5.4 on GB10:

1. **Loop attention needs FlashMLA-sparse or FlashInfer-MLA-sparse**, and both are Hopper / datacenter-Blackwell only.
   GLM-5.4 attends to several KV banks per layer (the KV the loop cycles share, plus a 128-token sliding window) and merges
   them with `merge_attn_states`, so the kernel must return the log-sum-exp next to the output. The sm12x sparse-MLA
   backends that exist for DeepSeek V3.2 don't.
2. **RadixArk's `modelopt_mixed` config isn't remapped onto the loop schedule.** GLM-5.4 renames its coda layers
   (physical 54–77 → slots 82–105) but only remaps `ignored_layers` / `modules_to_not_convert`. The NVFP4 checkpoint lists
   its quantized modules in `quantized_layers` (and exclusions in `ignore`), so the 24 coda MoE layers get built as **bf16**
   experts: ~58 GiB extra per rank at TP8, and the boot runs out of memory. This one affects any GPU, not just GB10.

## What's here

| Path | What |
|---|---|
| `patch/sm12x_sparse_mla.py` | Triton sparse-MLA forward for SM12x that returns `(out, lse)` like FlashMLA's sparse kernel. MQA latent layout (d_qk 576 = 512 + 64 rope, d_v 512), top-k gather by index, optional `topk_length`. Split-K path + combine kernel for small grids (decode, MTP verify). |
| `patch/apply_patch.py` | Applied at image build time; aborts if any anchor string is missing. (1) lets the FlashMLA-sparse backend register on capability 12.x, (2) routes its bf16 path to the kernel above on sm12x, (3) remaps `quantized_layers` / `ignore` from physical layers to every loop slot (and leaves entries for layers with no slot, like the MTP layer, untouched). |
| `patch/Dockerfile` | Three-line overlay on `vllm/vllm-openai:glm54-arm64-cu132` → `vllm-glm54:sm12x-p3`. Nothing compiled. |
| `recipes/` | Launch recipes (eugr spark-vllm-docker harness format) for eager, CUDA graphs + MTP k=2 (best) and k=3. |
| `tests/test_kernel.py` | Kernel vs fp32 reference (9 shapes incl. empty rows, `topk_length`, split-heavy decode) + a perf table. |
| `tests/test_layout.py` | Checks the quant remap against the real RadixArk config: `python3 test_layout.py config.json`. |
| `tests/tiny/` + `tests/tiny-model-smoke.sh` | A 6-layer GLM-5.4 with the real attention shapes and dummy weights, served on one Spark in a few GiB — tests the attention path in a minute instead of an 8-node boot. |
| `tools/memwatch.sh` | Boot watchdog: polls MemAvailable on every node, tears down below a threshold. On unified memory a node that runs out freezes hard before vLLM logs anything. |
| `tools/gate54.py` | Quality gate: 900-word essay (repetition / garbage check) + a parallel tool call. |

## Build

```bash
cd patch && docker build -t vllm-glm54:sm12x-p3 .     # on every node
```

Kernel test (mounts this repo's `patch/` as `/port`):

```bash
docker run --rm --gpus all -v $PWD/patch:/port -v $PWD/tests:/tests --entrypoint python3 vllm-glm54:sm12x-p3 /tests/test_kernel.py
```

## Results (8× DGX Spark, 200G RoCE, TP8, bf16 KV, 256K max context)

| Config | KV pool (tokens) | Decode, single stream |
|---|---|---|
| eager | 354,734 | 8.7 tok/s |
| + split-K decode kernel + CUDA graphs (breakable, auto) | 349,153 | 11.8 tok/s |
| + MTP k=1 (acceptance 0.72) | 306,547 | 17.5 tok/s |
| **+ MTP k=2** (0.59 per draft token, ~2.2 tok/step) | 303–314K | **19.1–20.4 tok/s** |
| + MTP k=3 (0.43 per draft token) | 299,974 | 18.3 tok/s |

At MTP k=2 (full bench):

| | |
|---|---|
| Decode, short / 32K context | 19.6 / 20.4 tok/s |
| Concurrency 1 / 2 / 4 / 8 (aggregate) | 20.2 / 30.2 / 43.0 / 61.5 tok/s |
| Cold prefill | 575–708 tok/s (115K prompt = 3.4 min to first token) |
| Needle at 50 % depth | 131K found (3.9 min), 250K found (8.1 min) |

Weights load in ~3 min (56 GiB per rank), boot to ready ~10 min. Every config passed the gate (coherent long prose,
parallel tool calls with the `glm47` parser, reasoning separated with `glm45`).

Kernel, one GB10, 8 heads (TP8), top-2048: 1 token 0.031 ms, 8 tokens 0.050 ms, 4096-token prefill chunk 41 ms.

Notes:
- `gpu_memory_utilization 0.75` is the ceiling: some nodes drop to 3–6 GiB free during load.
- The chat template has no thinking-off switch: `reasoning_effort` is `low` or `high`, default **max**.
- Not done yet: fp8 KV (`fp8_ds_mla` path not ported), `loop_kv_cache_layer_sharding`, vision, DFlash2.

## Status

Experimental, one cluster. The kernel is plain Triton, correct against a reference, not tuned beyond split-K.
Issues and PRs welcome.

License: Apache-2.0 (same as vLLM).
