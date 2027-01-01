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

## Choosing a config

One image (`vllm-glm54:sm12x-p4`) runs both. The KV precision is a single launch flag, so you can switch between them
without rebuilding. The fp8 code path only runs when `--kv-cache-dtype fp8_ds_mla` is set; without it, p4 behaves
exactly like the bf16-only p3.

| | **bf16 KV** (`recipes/glm-5.4-nvfp4-tp8-bf16kv.yaml`) | **fp8 KV** (`recipes/glm-5.4-nvfp4-tp8-fp8kv.yaml`) |
|---|---|---|
| KV pool, 8× GB10 | ~310K tokens (1.2 requests at 256K) | ~520K tokens (2.0 requests at 256K) |
| Precision | reference (what the model was trained with) | e4m3 latent with power-of-two scales per 128 values; rope stays bf16 |
| Quality evidence | quality gate, needles 131K / 250K | same gate and needles, plus exact recall 60/60 at ≤108K (identical to bf16) |
| Maturity | more runtime on it | newer; not yet run past 262K context |
| Pick it if | you want reference numerics, or are comparing against other hardware | you run long agent sessions or several large contexts at once |

Speed is the same for both (~20 tok/s single stream).

**More KV: DCP (decode context parallelism), fp8 KV only.** MLA's latent KV is shared by all heads, so under TP8 every
rank holds a full copy of the cache. `--decode-context-parallel-size N` splits the tokens across N ranks instead
(each rank stores every Nth token, attends over its share, and the partial results are merged exactly via their
log-sum-exp). Across Sparks the extra query gather and merge run over NCCL on the RoCE fabric, which is the speed cost.

| | **fp8 KV** | **fp8 KV + DCP2** (`recipes/glm-5.4-nvfp4-tp8-fp8kv-dcp2.yaml`) | fp8 KV + DCP4 (`recipes/experimental/…-dcp4.yaml`) |
|---|---|---|---|
| KV pool, 8× GB10 | ~520–540K tokens | **~884K tokens** (3.4 requests at 256K) | ~1.44M tokens (5.5 at 256K) |
| Cold prefill | 604–658 tok/s | 524–563 tok/s | 276–338 tok/s |
| Decode, short / 32K | 19.5 / 19.1 tok/s | 18.3 / 18.4 tok/s | 16.9 / 15.4 tok/s |
| Aggregate at 8 concurrent | 61.3 tok/s | 57.1 tok/s | 42.3 tok/s |
| Pick it if | speed matters most | **long agent sessions (our default)** | you need the biggest pool and can wait on prefill |

DCP2 is the knee: +64 % pool for 6–13 % speed. Not 2× because only the main latent is split (indexer keys,
the sliding window and buffers stay replicated). DCP2 is the tightest config on memory: one node dropped to 4 GiB
free during load. All three passed the same gate, recall 60/60 + 3/3 and needles at 131K / 250K.

`recipes/experimental/` holds the eager bring-up config, MTP k=3 and DCP4, kept for debugging and comparison.

Want the bf16-only version of everything? Tag `v0.3-bf16` is the repo before the fp8 work.

## What's here

| Path | What |
|---|---|
| `patch/sm12x_sparse_mla.py` | Triton sparse-MLA forward for SM12x that returns `(out, lse)` like FlashMLA's sparse kernels. MQA latent layout (d_qk 576 = 512 + 64 rope, d_v 512), top-k gather by index, optional `topk_length`. Split-K path + combine kernel for small grids (decode, MTP verify). Reads either the bf16 cache or the **fp8_ds_mla** cache (656-byte rows: e4m3 latent, 4 fp32 tile scales, bf16 rope, dequantized in registers; strided 64-row pages). |
| `patch/apply_patch.py` | Applied at image build time; aborts if any anchor string is missing. (1) lets the FlashMLA-sparse backend register on capability 12.x, (2) routes its bf16 path to the kernel above on sm12x, (3) remaps `quantized_layers` / `ignore` from physical layers to every loop slot (and leaves entries for layers with no slot, like the MTP layer, untouched), (4) routes FlashMLA's fp8 sparse decode call (`flash_mla_with_kvcache`, SM90/100 only) to the kernel on sm12x, which enables `--kv-cache-dtype fp8_ds_mla`. |
| `patch/Dockerfile` | Three-line overlay on `vllm/vllm-openai:glm54-arm64-cu132` → `vllm-glm54:sm12x-p4`. Nothing compiled. |
| `recipes/` | Launch recipes (eugr spark-vllm-docker harness format): `bf16kv` and `fp8kv` (both CUDA graphs + MTP k=2), `fp8kv-dcp2`, plus `experimental/` (eager, MTP k=3, DCP4). |
| `tests/test_kernel.py` | Kernel vs fp32 reference (9 shapes incl. empty rows, `topk_length`, split-heavy decode) + a perf table. |
| `tests/test_kernel_dcp.py` | DCP inputs: shards the cache over 2/4 simulated ranks (both interleave modes, `-1` holes, compacted indices, rows with nothing local), runs the kernel per rank and LSE-merges, vs attention over the full cache. Needs `test_kernel_fp8.py` next to it. |
| `tests/test_kernel_fp8.py` | fp8 path vs a reference on the dequantized cache (padded page strides, scalar `topk_length`), plus error vs the unquantized cache. |
| `tests/test_layout.py` | Checks the quant remap against the real RadixArk config: `python3 test_layout.py config.json`. |
| `tests/tiny/` + `tests/tiny-model-smoke.sh` | A 6-layer GLM-5.4 with the real attention shapes and dummy weights, served on one Spark in a few GiB — tests the attention path in a minute instead of an 8-node boot. |
| `tools/memwatch.sh` | Boot watchdog: polls MemAvailable on every node, tears down below a threshold. On unified memory a node that runs out freezes hard before vLLM logs anything. |
| `tools/gate54.py` | Quality gate: 900-word essay (repetition / garbage check) + a parallel tool call. |
| `tools/recall54.py`, `tools/needle54.py` | Exact-recall probe (20 random 12-char codes + a 64-digit serial at 16K/64K/128K) and needle-in-a-haystack, for KV precision A/B. |

## Build

```bash
cd patch && docker build -t vllm-glm54:sm12x-p4 .     # on every node
```

Kernel test (mounts this repo's `patch/` as `/port`):

```bash
docker run --rm --gpus all -v $PWD/patch:/port -v $PWD/tests:/tests --entrypoint python3 vllm-glm54:sm12x-p4 /tests/test_kernel.py
```

## Results: bf16 KV (8× DGX Spark, 200G RoCE, TP8, 256K max context)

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

## Results: fp8 KV (`--kv-cache-dtype fp8_ds_mla`, image p4)

Same cluster and settings; the only change is the KV cache dtype.

| | bf16 KV | fp8 KV |
|---|---|---|
| KV pool | 309–314K tokens | **519K tokens** (+65 %) |
| Decode, single stream (MTP k=2) | 19.1–20.4 tok/s | 19.8 tok/s |
| Exact recall (60 codes + 3 serials, 14K/54K/108K) | 60/60, 3/3 | 60/60, 3/3 |
| Needle 250K | found | found (131K too) |
| Quality gate | pass | pass |

Full bench, same settings as the bf16 run:

| | bf16 KV | fp8 KV |
|---|---|---|
| Decode, short / 32K context | 19.6 / 20.4 tok/s | 19.5 / 19.1 tok/s |
| Concurrency 1 / 2 / 4 / 8 (aggregate) | 20.2 / 30.2 / 43.0 / 61.5 tok/s | 18.9 / 28.4 / 43.9 / 61.3 tok/s |
| Cold prefill 1.9K / 7.3K / 29K / 116K | 708 / 658 / 620 / 575 tok/s | 626 / 658 / 640 / 604 tok/s |
| MTP acceptance (k=2) | 0.59 | 0.58 |

16 concurrent requests (fp8 only): 59.6 tok/s aggregate. `max_num_seqs` is 8, so half of them queue; this shows
queuing, not 16-way decode. `max_num_seqs` stays at 8 on purpose: even the fp8 pool holds only ~5 sequences
at 100K tokens each, so more slots would mostly lead to preemption and recompute for long-context agent workloads.
Raise it only if your requests are short.

Not 2x because the indexer keys and the sliding-window cache don't shrink. On GB10 GLM writes power-of-two scales
(continuous scales need SM100 / TP1). The recall probe was saturated on both, so it shows no loss, not a measured zero.

## Results: DCP (fp8 KV, image p4, same bench as above)

| | fp8 KV | + DCP2 | + DCP4 |
|---|---|---|---|
| KV pool | 538,489 | **883,878** | 1,443,267 |
| Cold prefill 1.9K / 7.3K / 29K / 116K | 626 / 658 / 640 / 604 | 557 / 563 / 539 / 524 | 278 / 330 / 338 / 276 tok/s |
| Decode, short / 32K | 19.5 / 19.1 | 18.3 / 18.4 | 16.9 / 15.4 tok/s |
| Concurrency 1 / 2 / 4 / 8 / 16 | 18.9 / 28.4 / 43.9 / 61.3 / 59.6 | 17.3 / 27.5 / 41.9 / 57.1 / 56.8 | 15.4 / 22.8 / 34.4 / 42.3 / 40.9 tok/s |
| Needle 131K / 250K, time to first token | — | 4.2 / 8.4 min | 7.8 / 17.1 min |
| MTP acceptance | 0.58 | 0.57 | 0.59 |

`max_num_seqs` stays 8 in all three, so the 16-way row is queuing.

## Tried and rejected: DFlash2 drafter

[`Inferact/GLM-5.4-DFlash2`](https://huggingface.co/Inferact/GLM-5.4-DFlash2) (1.92B, `method: dflash`, k=7, probabilistic
draft + block rejection), on the DCP2 config:

| | MTP k=2 | DFlash2 k=7 |
|---|---|---|
| KV pool | 883,878 | 807,463 |
| Tokens per step | 2.15 | 2.74 (25 % of 7 accepted) |
| Decode, short / 32K | 18.3 / 18.4 | 16.6 / 18.1 tok/s |
| Concurrency 1 / 2 / 4 / 8 | 17.3 / 27.5 / 41.9 / 57.1 | 15.5 / 22.4 / 28.8 / 36.8 tok/s |
| Cold prefill | ~545 | ~540 tok/s |

The drafter has 12 KV heads, so it can't be split 8 ways: every rank runs the full 1.9B bf16 model each step, plus
verifying 8 tokens per sequence instead of 3. On 273 GB/s that costs more than the extra 0.6 tokens per step buy, and
the gap grows with load. If you try it anyway, set `"draft_tensor_parallel_size": 1` in the speculative config;
left unset it defaults to the target TP and fails with `total_num_kv_heads % tp_size`.

## Recommended host setting: turn off proactive memory compaction

Long prefills can slow down every 30 to 35 seconds even though nothing is wrong with vLLM or the network. The cause is
Linux background memory compaction. With weights and KV cache filling unified memory, the little that is left fragments.
Above 90% fragmentation the kernel starts compacting in the background, makes no real progress, and retries about every
32 s. GPU work on that node slows down during each pass, and with TP8 the other seven nodes wait for it.

On every node:

```bash
echo 'vm.compaction_proactiveness = 0' | sudo tee /etc/sysctl.d/90-gb10-compaction.conf
sudo sysctl -p /etc/sysctl.d/90-gb10-compaction.conf
```

The kernel still compacts on demand when an allocation needs it. To undo: delete the file and run
`sudo sysctl -w vm.compaction_proactiveness=20`.

Measured in one engine process without a restart, cold ~117K-token prompts, only the sysctl changed:

| `vm.compaction_proactiveness` | Prefill | Slowest 4K chunk | Compaction passes (8 nodes) |
|---|---|---|---|
| 0 | 782 tok/s | 5.6 s | 0 |
| 20 (default) | 728 tok/s | 7.6 s | 15 |
| 0 | 761 tok/s | 5.6 s | 0 |

- This was on a newer vLLM nightly (c314ea5e6) with these patches, not the p4 image. On p4 the nodes were only 26 to 72%
  fragmented and no pass ran (753 to 763 tok/s with the default). Any build can hit it once fragmentation passes 90%.
- These numbers also come from a faster network setup than the results tables above, so don't compare them directly.
- To check: `grep compact_daemon_migrate_scanned /proc/vmstat` rises while serving if background compaction is running.
- Not tested: decode, single-node setups, and weeks of uptime with it off.

Details: [vllm-project/vllm#79577](https://github.com/vllm-project/vllm/issues/79577).

## Common to all

Weights load in ~3 min (56 GiB per rank), boot to ready ~10 min. Every config passed the gate (coherent long prose,
parallel tool calls with the `glm47` parser, reasoning separated with `glm45`).

Kernel, one GB10, 8 heads (TP8), top-2048: 1 token 0.031 ms, 8 tokens 0.050 ms, 4096-token prefill chunk 41 ms.

Notes:
- `gpu_memory_utilization 0.75` is the ceiling: some nodes drop to 3–6 GiB free during load.
- The chat template has no thinking-off switch: `reasoning_effort` is `low` or `high`, default **max**.
- Clients must allow at least ~2K output tokens: GLM-5.4 always reasons first, and a short `max_tokens` returns empty content.
- Not done yet: `loop_kv_cache_layer_sharding`, a longer `max_model_len` on the bigger pools, vision.

## Status

Experimental, one cluster. The kernel is plain Triton, correct against a reference, not tuned beyond split-K.
Issues and PRs welcome.

License: Apache-2.0 (same as vLLM).
