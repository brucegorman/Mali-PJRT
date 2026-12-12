# Tiny ViT batch sweep on the vivo Y36m

> **Superseded ratios.** The throughput ratios on this page predate Campaign C. Those runs did not pin CPU threads per model, control background processes, or separate the effect of the GPU counter sampler. Use the [Campaign C final table](../campaign-c/FINAL_TABLE.md) for current ratios. The measurements here remain as recorded.

All compilation and training ran on the phone with the pinned IREE compiler and the CIFAR-10 fixture. Every timed trial discarded one warm-up and synchronized after each update. Training time excludes compilation and validation. Trials rotated device/precision order within each batch, with at least 20 s of cooling, thermal status 0, and a CPU/GPU start cap of 38 °C. The device allocator statistic is the worker's IREE counter at exit. The pinned Vulkan release path omits a statistics decrement, so reported peaks can grow with the number of updates. [Allocator source audit](ALLOCATOR.md) [Raw trials and sample fingerprints](sweep-results.json) · [Reproduction commands](REPRODUCE.md)

## Capacity probe

| Batch | Precision | Outcome | Allocator peak (MiB) | Compile/load (s) |
|---:|---|---|---:|---:|
| 64 | fp32 | 24 updates completed | 2233.11 | 15.45 |
| 64 | mixed | 24 updates completed | 1822.21 | 18.84 |

[Capacity records, allocator output and Android MemAvailable](capacity.json)

## Formal throughput

| Batch | Steps | CPU FP32 | CPU mixed | Mali FP32 | Mali mixed | Best CPU | Best Mali | Mali / CPU |
|---:|---:|---:|---:|---:|---:|---|---|---:|
| 2 | 420 | 52.30 | 41.53 | 60.25 | 66.20 | cpu-fp32 | mali-mixed | 1.266× |
| 4 | 370 | 54.59 | 48.91 | 92.20 | 96.10 | cpu-fp32 | mali-mixed | 1.760× |
| 8 | 315 | 63.51 | 61.67 | 154.20 | 152.06 | cpu-fp32 | mali-fp32 | 2.428× |
| 16 | 225 | 75.20 | 81.62 | 291.69 | 300.85 | cpu-mixed | mali-mixed | 3.686× |
| 32 | 180 | 80.67 | 87.72 | 309.46 | 363.54 | cpu-mixed | mali-mixed | 4.144× |
| 64 | 125 | 121.38 | 115.77 | 373.10 | 404.58 | cpu-fp32 | mali-mixed | 3.333× |

Images/s, median of three trials. † marks a configuration outside the original 24-step loss or checkpoint tolerance. Each ratio uses only eligible configurations.

The 72 accepted timing windows ranged from 11.63 to 72.10 s, with start temperatures 26.2–30.8 °C. The fixed CPU FP32 batch-8 control ran 180 updates at 62.07, 64.05, 63.23 images/s in chronological order. The range was 3.1% of the control median.

The recorded battery snapshots report USB power.

## On-device compiler and memory measurements

| Batch | Precision | Timed peak MiB | 24-update peak MiB | Trace/lower s | Compile/load s |
|---:|---|---:|---:|---:|---:|
| 2 | cpu-fp32 | — | — | 0.58 | 3.05 |
| 2 | cpu-mixed | — | — | 0.66 | 3.20 |
| 2 | mali-fp32 | 3388.31 | 228.21 | 0.58 | 15.20 |
| 2 | mali-mixed | 3365.78 | 220.86 | 0.63 | 18.44 |
| 4 | cpu-fp32 | — | — | 0.64 | 3.06 |
| 4 | cpu-mixed | — | — | 0.68 | 3.15 |
| 4 | mali-fp32 | 3246.72 | 245.55 | 0.60 | 15.55 |
| 4 | mali-mixed | 3243.50 | 239.37 | 0.62 | 17.42 |
| 8 | cpu-fp32 | — | — | 0.60 | 3.31 |
| 8 | cpu-mixed | — | — | 0.66 | 3.40 |
| 8 | mali-fp32 | 4261.54 | 363.56 | 0.60 | 14.21 |
| 8 | mali-mixed | 3619.68 | 306.90 | 0.65 | 18.03 |
| 16 | cpu-fp32 | — | — | 0.62 | 3.42 |
| 16 | cpu-mixed | — | — | 0.62 | 3.60 |
| 16 | mali-fp32 | 5625.83 | 647.82 | 0.57 | 16.30 |
| 16 | mali-mixed | 4758.87 | 546.24 | 0.64 | 18.26 |
| 32 | cpu-fp32 | — | — | 0.57 | 3.75 |
| 32 | cpu-mixed | — | — | 0.64 | 3.91 |
| 32 | mali-fp32 | 8192.39 | 1156.21 | 0.59 | 15.32 |
| 32 | mali-mixed | 6739.28 | 950.00 | 0.64 | 17.36 |
| 64 | cpu-fp32 | — | — | 0.63 | 3.85 |
| 64 | cpu-mixed | — | — | 0.64 | 4.02 |
| 64 | mali-fp32 | 11139.63 | 2233.11 | 0.58 | 14.94 |
| 64 | mali-mixed | 9094.51 | 1822.21 | 0.61 | 16.49 |

Least-squares model `peak MiB = fixed MiB + slope MiB × batch`. The fixed 24-update cohort controls the number of preloaded input batches. The timed cohort uses the median allocator peak with a batch-dependent window.

| Cohort | Precision | Fixed MiB | MiB per image | R² |
|---|---|---:|---:|---:|
| 24-update | mali-fp32 | 123.85 | 32.79 | 0.9992 |
| 24-update | mali-mixed | 130.05 | 26.23 | 0.9984 |
| timed | mali-fp32 | 3244.25 | 130.07 | 0.9759 |
| timed | mali-mixed | 3082.78 | 97.82 | 0.9828 |

The largest completed timing reported 11,139.63 MiB, while Android reported 5,606.90 MiB of total RAM. The fitted coefficients describe the allocator's accounting, with no measurement of actual live device-memory peaks. [Allocator source audit](ALLOCATOR.md)

The model has 64 patches, width 64, three blocks, four heads and an MLP width of 128. One FP32 `64 × 64` activation is 16 KiB. Per block, a backpropagation working estimate counts two residual inputs, two normalized outputs, Q/K/V and context (eight such activations, 128 KiB), attention probabilities (`4 × 64 × 64 × 4`, 64 KiB), and pre/post-GELU tensors (`2 × 64 × 128 × 4`, 64 KiB). With one mean and inverse standard deviation per token, the seven normalizations add `7 × 2 × 64 × 4` bytes (3.5 KiB). The normalized `64 × 48` patch input adds 12 KiB and the final residual adds 16 KiB. The estimate is `3 × 256 + 3.5 + 12 + 16 = 799.5 KiB` per image of distinct values. Preloading 24 raw uint8 images and int32 labels per batch lane accounts for only `24 × (3,072 + 4)` = 73,824 B per image of batch size.

| Batch | Precision | Training executable transient allocation (MiB) |
|---:|---|---:|
| 8 | fp32 | 12.56 |
| 8 | mixed | 10.55 |
| 16 | fp32 | 23.91 |
| 16 | mixed | 20.10 |
| 64 | fp32 | 87.19 |
| 64 | mixed | 71.01 |

These sizes are static Stream allocations emitted by the pinned phone compiler. [Allocation instructions and IR fingerprints](allocation-plan.json)

| FP32 batch-16 updates | IREE counter (MiB) | Worker training-end VmHWM (MiB) |
|---:|---:|---:|
| 1 | 78.20 | 65.44 |
| 8 | 251.56 | 70.72 |
| 24 | 647.82 | 84.80 |
| 225 | 5625.83 | 263.09 |

At fixed batch 16 the counter grows by 24.77 MiB per extra update. Each additional resident batch adds only 0.047 MiB of logical input data. The single-update Stream transient arena is 23.91 MiB, or 96.5% of the observed per-update growth. The growth agrees with repeated temporary allocation accounting. Android process RSS and compiler reservations describe different quantities. [Step-budget control records](memory-steps.json) · [Vulkan allocator free path](ALLOCATOR.md)

## Numerical checks

24/24 Mali checks met the original 24-update tolerances. The largest absolute loss difference was 0.01008, and the largest relative checkpoint L2 error was 0.000667. The archive retains independent comparisons against matched-precision CPU and CPU FP32, with unrounded loss series and squared checkpoint norms.

## Dispatch profiles

The FLOP counts cover the source matrix multiplies, including both backward passes. Non-matmul groups are reported by time. Fused epilogues are included in the duration of their dispatch. The wall–GPU difference includes all work outside timestamped dispatch and copy intervals.

### profile-b16-mixed

193 dispatches per update over seven synchronized measured updates after one discarded warm-up. The GPU and wall medians were 49.310 ms and 82.905 ms. The wall and GPU medians are from the per-dispatch instrumented run. The effective model-matmul rates were 9.26 GFLOP/s over wall and 15.57 GFLOP/s over timestamped GPU work. [Raw timestamps](profile-b16-mixed-timestamps.json) · [Full dispatch distribution](profile-b16-mixed-dispatch.csv)

| Group | Dispatches | ms | GPU slot share | Effective GFLOP/s |
|---|---:|---:|---:|---:|
| Forward matmul | 20 | 5.859 | 11.66% | 44.03 |
| dX matmul | 25 | 14.223 | 28.30% | 21.23 |
| dW matmul | 14 | 9.001 | 17.91% | 23.07 |
| Softmax | 41 | 8.608 | 17.13% | — |
| LayerNorm | 36 | 4.080 | 8.12% | — |
| Elementwise | 24 | 3.774 | 7.51% | — |
| Copy | 33 | 4.709 | 9.37% | — |
| Unclassified matmul | 0 | 0.000 | 0.00% | — |

The parameter dX dispatches with `[N,K]` RHS indexing account for 21.22% of slot medians. Mapped contractions account for 100.00% of source matmul work. The median update has 0 explicit Vulkan buffer copies taking 0.000 ms. The Copy row counts shader dispatches.

### profile-b64-mixed

193 dispatches per update over seven synchronized measured updates after one discarded warm-up. The GPU and wall medians were 135.883 ms and 168.758 ms. The wall and GPU medians are from the per-dispatch instrumented run. The effective model-matmul rates were 18.19 GFLOP/s over wall and 22.60 GFLOP/s over timestamped GPU work. [Raw timestamps](profile-b64-mixed-timestamps.json) · [Full dispatch distribution](profile-b64-mixed-dispatch.csv)

| Group | Dispatches | ms | GPU slot share | Effective GFLOP/s |
|---|---:|---:|---:|---:|
| Forward matmul | 20 | 15.062 | 11.15% | 68.51 |
| dX matmul | 25 | 36.671 | 27.16% | 32.94 |
| dW matmul | 14 | 27.775 | 20.57% | 29.90 |
| Softmax | 41 | 18.820 | 13.94% | — |
| LayerNorm | 40 | 14.819 | 10.97% | — |
| Elementwise | 23 | 6.356 | 4.71% | — |
| Copy | 30 | 15.529 | 11.50% | — |
| Unclassified matmul | 0 | 0.000 | 0.00% | — |

The parameter dX dispatches with `[N,K]` RHS indexing account for 20.59% of slot medians. Mapped contractions account for 100.00% of source matmul work. The median update has 0 explicit Vulkan buffer copies taking 0.000 ms. The Copy row counts shader dispatches.

## Layout ablation at batch 64

A uses the original layout, and B uses `--vit-pack-dx`. The variant preserves the original forward rounding, FP32 backward accumulation and dW reduction. It inserts barriers before the dX parameter cast. Every sample ran the same number of synchronized updates.

| Order | Layout | Window s | Images/s |
|---:|---|---:|---:|
| 1 | A | 19.784 | 404.36 |
| 2 | B | 36.248 | 220.70 |
| 3 | B | 35.991 | 222.28 |
| 4 | A | 17.054 | 469.09 |

The medians were 436.73 images/s for A and 221.49 for B (-49.28%). At 24 updates the packed vs original maximum loss difference was 0, with final weight relative L2 0. [ABBA samples, packing evidence and CPU numerical comparisons](layout-abba.json)

The Flow dumps show 193 dispatches with A and 218 with B. The five distinct parameter dX executable shapes change from `[N,K]` to `[K,N]` RHS storage. Both layouts use FP16 parameter storage and the `SPIRVBaseVectorize` pipeline for those kernels. The timing measures the entire layout rewrite. The contribution of the extra dispatches versus changes inside kernels remains unmeasured.

## Prediction check

The fastest qualified Mali case was **404.58 images/s** at batch 64, or **19.41 effective end-to-end matmul GFLOP/s**. The same-batch CPU baseline was **121.38 images/s**, giving **3.33×**. This metric counts two operations per MAC, with 47,976,192 matmul FLOPs per training image. It includes both matmul gradients except for the patch-embedding input gradient, which is unnecessary for training.

The median rose from 363.54 to 404.58 images/s between batch 32 and 64 (+11.3%). The largest best-to-best ratio was **4.14× at batch 32**. The CPU baseline strengthens as batch grows, so the batch at peak Mali throughput can have a lower ratio.

The three Mali samples at the fastest batch were 463.57, 391.50, 404.58 images/s. The controls and launch temperatures describe the experimental conditions. They do not isolate clock frequency or scheduling effects.

The follow-up reports whole-step timestamps and the wall-only dispatch slopes separately. The legacy difference between wall time and summed dispatch timings contains GPU gaps, host work and profiler effects. [Follow-up results](followup/README.md)

## Unexplained

The driver or frequency mechanism behind the tiny-chain timing anomaly and the between-run variation in the unpacked ABBA baselines remain unresolved. Actual peak live memory has yet to be measured. [Follow-up evidence and limitations](followup/README.md#unexplained)
