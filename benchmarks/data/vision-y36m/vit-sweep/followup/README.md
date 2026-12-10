# Tiny ViT follow-up on the vivo Y36m

All graphs compiled and ran on the phone. The follow-up probes use an opt-in diagnostic build, and the formal throughput measurements use the normal worker. Timing records include run-boundary thermal and battery snapshots. [Reproduction](REPRODUCE.md)

## Timestamp calibration

Each Flow dispatch reads the preceding output and computes `x*x + 0.125`. The phone compiler's executable-configuration dump verifies the dispatch count for every chain. The whole mode writes a single timestamp pair around the invocation. Detail adds a pair around each dispatch or explicit copy. The legacy logging control also emits one line per dispatch. Fit ordinary least squares to each N's median synchronized wall time after three warm-ups. The intercept covers constant costs in this launch path. The slope includes shader work and the cost of recording and executing dependent dispatches. [Raw timings and compiler counts](micro-bracket.json)

| Tensor | Mode | Intercept ms | c µs/dispatch | R² |
|---|---|---:|---:|---:|
| 1 KiB | off | 4.550 | 65.18 | 0.9604 |
| 1 KiB | whole | 4.918 | 9.58 | 0.9601 |
| 1 KiB | detail | 4.510 | 17.13 | 0.9880 |
| 1024 KiB | off | 11.284 | 172.74 | 0.9545 |
| 1024 KiB | whole | 10.636 | 159.12 | 0.9591 |
| 1024 KiB | detail | 10.497 | 166.33 | 0.9665 |

For 1 KiB, detail minus off is **-48.04 µs per dispatch**. Detail minus whole is **+7.55 µs per dispatch**. These are signed differences between timing modes. They include query recording, readback and scheduling effects.

For 1024 KiB, detail minus off is **-6.41 µs per dispatch**. Detail minus whole is **+7.21 µs per dispatch**. These are signed differences between timing modes. They include query recording, readback and scheduling effects.

At N=200, adding legacy per-dispatch stderr logging changed the wall median by +0.342 ms. This is a one-shape difference measured with the same timestamp pairs.

The tiny-chain whole GPU slope is 6.06 µs/dispatch. This separately measures the dependency chain and GPU work inside the bracket.

| 1 MiB chain N | Off wall ms | Whole wall ms | Detail wall ms |
|---:|---:|---:|---:|
| 1 | 5.156 | 5.745 | 5.943 |
| 10 | 8.504 | 8.238 | 8.768 |
| 50 | 23.700 | 21.556 | 19.861 |
| 100 | 37.356 | 34.865 | 33.777 |
| 200 | 47.375 | 42.651 | 47.986 |
| 400 | 77.062 | 71.850 | 73.218 |

Every chain dispatch loads and stores its full tensor. The larger slope includes that additional GPU work and memory traffic. The capture supplies no cache or DRAM counters to break those costs down.

## Interleaved 1 KiB anomaly check

| N | Off median [range], ms | Whole median [range], ms | Detail median [range], ms |
|---:|---:|---:|---:|
| 1 | 5.115 [3.828] | 5.756 [3.611] | 5.873 [3.149] |
| 100 | 16.198 [11.134] | 7.782 [6.371] | 7.649 [5.579] |
| 400 | 27.737 [14.749] | 11.498 [5.928] | 12.475 [8.093] |

The interleaved off fit has c **52.45 µs/dispatch**, intercept 7.591 ms and R² 0.9281.
The interleaved whole fit has c **13.92 µs/dispatch**, intercept 6.020 ms and R² 0.9869.
The interleaved detail fit has c **16.44 µs/dispatch**, intercept 5.920 ms and R² 0.9995.

The GPU HAL sensor ranged from 33.13 to 39.49 °C across these samples. At N=400, launch medians were 35.95 °C off and 36.71 °C whole. The slower mode started cooler in this comparison.

The raw records contain GPU-node reads and HAL temperatures immediately before and after every sample. The shell could not read the sysfs frequency nodes. Perfetto accepted the GPU frequency tracepoint but emitted no frequency events during these captures. Both modes follow the same diagnostic runtime queue submission and blocking timeline semaphore wait in pinned IREE `vulkan_device.cc` and `native_semaphore.cc`. Whole adds reset/write commands and reads queries on command-buffer release with no Vulkan WAIT bit. [Interleaved samples](interleaved.json) · [Frequency trace audit](frequency-audit.json) · [Timestamp hooks](build_diagnostic.py)

| N=400 mode | Wall ms | Record ms | Submit ms | Semaphore wait ms | Release ms |
|---|---:|---:|---:|---:|---:|
| off | 31.756 | 3.074 | 4.954 | 21.574 | 0.472 |
| whole | 12.518 | 3.004 | 0.183 | 6.584 | 0.589 |
| detail | 14.032 | 3.098 | 0.330 | 6.920 | 1.108 |

Off exceeds whole by 4.77 ms inside submission and 14.99 ms inside the blocking semaphore wait, using differences of phase medians. Recording differs by 0.07 ms. These timings bracket the unchanged IREE calls in a separate worker. They locate the anomaly in the driver-side submission and completion path. They cannot distinguish GPU frequency from driver scheduling inside that path. [Raw queue phase samples](interleaved-queue.json)

## Tiny ViT with one timestamp pair

| Batch | Off wall ms | Whole wall ms | Whole GPU ms | Paired wall − GPU ms | Tiny-chain off c × 193 ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 55.074 | 57.915 | 45.316 | 12.920 | 10.123 |
| 64 | 140.605 | 144.404 | 120.395 | 22.732 | 10.123 |

ABBA uses off, whole, whole, off. Each trial has one discarded warm-up and fifteen training updates. The columns use pooled medians for their mode, with a per-update subtraction before taking the residual median. The latter still includes the timestamp pair, shared blocking wait and submission path. The tiny-chain wall slope also includes GPU work, and the training graph uses different dispatches and dependencies. Its product with the compiled ViT dispatch count is a comparison scale.

[Batch 16 off r1](b16-mixed-base-off-r1.json) · [Batch 16 whole r2](b16-mixed-base-whole-r2.json) · [Batch 16 whole r3](b16-mixed-base-whole-r3.json) · [Batch 16 off r4](b16-mixed-base-off-r4.json)

[Batch 64 off r1](b64-mixed-base-off-r1.json) · [Batch 64 whole r2](b64-mixed-base-whole-r2.json) · [Batch 64 whole r3](b64-mixed-base-whole-r3.json) · [Batch 64 off r4](b64-mixed-base-off-r4.json)

Short wall-only runs versus the formal wall time (`1000 × batch / img/s`) gave batch 16 55.07 ms versus 53.18 ms (+3.6%) and batch 64 140.61 ms versus 158.19 ms (-11.1%). These comparisons combine different update windows and campaigns, so they describe run-to-run variation. [Formal throughput inputs](../sweep-results.json)

## Live memory

Actual live device-memory peaks have yet to be measured. The original allocator counter includes freed buffers. [Pinned-source audit](../ALLOCATOR.md)

## Batch 64 layout ablation profile

| Group | Original dispatches | Packed dispatches | Original ms | Packed ms | Δ ms |
|---|---:|---:|---:|---:|---:|
| Forward matmul | 20 | 20 | 13.934 | 31.043 | +17.110 |
| dX matmul | 25 | 25 | 33.057 | 45.236 | +12.179 |
| dW matmul | 14 | 14 | 23.120 | 50.552 | +27.432 |
| Softmax | 41 | 41 | 15.387 | 31.654 | +16.267 |
| LayerNorm | 40 | 46 | 10.282 | 19.071 | +8.790 |
| Elementwise | 23 | 23 | 4.464 | 6.585 | +2.121 |
| Copy | 30 | 49 | 12.472 | 33.536 | +21.064 |
| Unclassified matmul | 0 | 0 | 0.000 | 0.000 | +0.000 |

The difference of the synchronized wall medians is 185.582 ms. The difference of median summed GPU intervals is 104.605 ms. Group times sum the slot medians from the profiling runs, so their differences need not sum to the difference of the median per-step totals. [Original raw distribution](b64-mixed-base-detail-dispatch.csv) · [Packed raw distribution](b64-mixed-packed-detail-dispatch.csv)

| Largest positive deltas by compiled name suffix | Base / packed calls | Delta ms | Pipeline (base → packed) |
|---|---|---:|---|
| `matmul_192x64x4096_f32xf16xf32` | 3 / 3 | +9.108 | SPIRVBaseVectorize → SPIRVBaseVectorize |
| `transpose_4096x128_f32` | 0 / 3 | +7.197 | — → SPIRVBaseVectorize |
| `matmul_128x64x4096_f32xf16xf32` | 3 / 3 | +5.972 | SPIRVBaseVectorize → SPIRVBaseVectorize |
| `matmul_64x64x4096_f32xf16xf32` | 3 / 3 | +5.877 | SPIRVBaseVectorize → SPIRVBaseVectorize |
| `transpose_3x64x4x64x16_f32` | 0 / 3 | +5.452 | — → SPIRVBaseVectorize |
| `transpose_4096x64_f32` | 1 / 7 | +5.428 | SPIRVBaseVectorize → SPIRVBaseVectorize |
| `reduction_4096x64_f32` | 16 / 22 | +5.231 | SPIRVSubgroupReduce → SPIRVSubgroupReduce |
| `batch_matmul_256x64x16x64_f32xf16xf32` | 6 / 6 | +5.220 | SPIRVBaseVectorize → SPIRVBaseVectorize |

The suffix comparison strips compiler-assigned dispatch ordinals. A split or fused kernel can change its suffix, so timings remain per executable occurrence and the complete records retain both sides. [Per-dispatch comparison and tiles](layout-deltas.json) · [Base compiler evidence](b64-mixed-base-detail-codegen.json) · [Packed compiler evidence](b64-mixed-packed-detail-codegen.json)

The original wall-only ABBA increased time by 142.41 ms/update, calculated as `1000 × batch × (1/B − 1/A)`. The two detail profiles are separate runs with timestamp and logging effects. Their time differences explain where the observed GPU time went in those profiles. [Wall-only ABBA](../layout-abba.json)

The five parameter dX shapes keep `SPIRVBaseVectorize` and their original tile choices. For example, `4096×128×64` keeps `[[8,32],[4,4],[0,0,4]]`. Its base `main_dispatch_103` writes both the gradient and a transposed activation in one generic epilogue. The packed executable writes just the gradient there and emits a separate `transpose_4096x128_f32`. The wider profile has more copy and LayerNorm dispatches, and several unchanged-shape dW and forward matmuls also take longer. The dX scalar-pipeline hypothesis does not match the codegen. [Base and packed paired shapes, tiles and timing](layout-deltas.json)

The MLP packs one `1024×1024` FP16 weight whose original output-column stride was 2,048 bytes. The weight reuse inside that large GEMM paid for the extra transpose in the standalone probe. Tiny ViT applies packing to narrower projections across the model. Its parameter dX reduction widths are 10, 64, 128 and 192, giving 20–384-byte strides with FP16 storage. The smaller stride to remove and the observed loss of activation fusion leave less room for packed weight reads to pay off. The custom VJP and barrier were tested together. [MLP measured comparison](../../../../OPTIMIZATION_LOG.md#change-the-input-gradient-layout) · [Tiny ViT layout evidence](../layout-abba.json)

## Unexplained

- **Tiny-chain `off` mode anomaly**: Follow-up HWCPipe `GPU_ACTIVE` measurements (`N=400`, interleaved `off` vs `whole`) show that `off` (`30.86 ms` median wall vs `12.61 ms` `whole`) runs its active GPU span at roughly **~122 MHz** over `17.67 ms` (vs **~395 MHz** over `2.56 ms` in `whole`), accumulates **2.15×** as many `gpu_active_cycles` (`2.174M` vs `1.011M`) with only `1.15×` `core_active_cycles`, and waits longer before GPU activity starts (`12.29 ms` vs `5.77 ms`). The closed-source Vulkan driver mechanism that causes missing timestamp query pools to inflate front-end cycles and suppress the active cycle rate remains unresolved. [Frequency study](../frequency/README.md#3-1-kib-微基准n400-交错-off-vs-whole)
- **Between-run variation in unpacked Tiny ViT**: In 6 formal no-timestamp repeats at batch 64 (`442.41–469.36 images/s`, 6.09% spread), effective GPU frequency stayed nearly constant (`828.99–836.40 MHz`, CV 0.33%, `r = -0.770`) and throughput tracked total `gpu_active_cycles` instead (`r = -0.997`, +6.34% cycles with a proportional FMA utilization drop from 26.39% to 24.89%), whereas batch 16 (`291.68–312.88 images/s`) ran at **599.51–628.29 MHz** (`r = +0.755`, normalizing CV from 2.27% to 1.48%). Still unresolved: whether the batch-64 cycle inflation comes from MT6833 DRAM/EMI DVFS or memory contention (bus/L2 counters are zero on this SoC), why the historical ~404 / 391.5 images/s (16%) troughs did not recur in those 6 runs, and batch 16's residual 4.05% fluctuation. [Frequency study](../frequency/README.md#2-vit-正式测量无-timestamp的频率与吞吐关系)
- Whole-bracket residuals contain combined host costs. Their attribution to individual stages is unmeasured. [Whole timestamp measurements](#tiny-vit-with-one-timestamp-pair)
- Individual effects of the custom VJP and the barrier were not isolated. The detail-mode wall difference outside the GPU interval sums and the slowdown of unchanged-shape matmuls remain unassigned. [Layout comparison](#batch-64-layout-ablation-profile)
- Actual live device-memory peaks have now been measured in a separate diagnostic build (`22.13 MiB + 1,161.98 KiB/image` mixed); only the internal split of the ~3.3–4.0 MiB driver overhead (`smaps`/`dumpsys` minus HAL/Vulkan ledger) across shaders, descriptors, and `mali_kbase` kernel metadata remains unassigned. [Memory report](../memory/README.md)
