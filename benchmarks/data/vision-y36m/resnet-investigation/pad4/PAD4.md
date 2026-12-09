# ResNet-8 stem pad4 on the vivo Y36m

The FP32 im2col variant appends one zero-valued input channel after image normalization and inserts zero weights at the matching stem channel. The original stem weights and the initialization of all subsequent layers are preserved. The stem's lowered dW GEMM changes from `16 × 27 × 16384` to `16 × 36 × 16384` in M, N, K order. The 27 and 36 values are N for dW and K for the stem forward matmul.

## Throughput

One discarded warm-up per trial, three fresh repeats per configuration and rotating order. The timer excludes compilation, warm-up, validation and checkpoint readback. The original 20 s cooling period and 38 °C launch cap apply. Observed start temperatures were 26.6–31.5 °C, and timing windows were 12.36–29.67 s. The starting battery snapshot records USB power. [Unrounded trials and conditions](pad4-results.json)

| Batch | Updates | CPU native img/s | CPU im2col-pad4 img/s | Mali im2col-pad4 img/s | Fastest CPU baseline | Mali / CPU |
|---:|---:|---:|---:|---:|---|---:|
| 2 | 560 | 86.93 | 47.85 | 37.83 | cpu-native | 0.435× |
| 8 | 264 | 170.69 | 97.58 | 96.33 | cpu-native | 0.564× |
| 16 | 156 | 190.76 | 95.80 | 137.22 | cpu-native | 0.719× |

Each CPU baseline uses the faster of the two configurations from this campaign.

## Numerical controls and long batch-2 drift

At 24 updates, **12/12** comparisons met the original loss and weight tolerances. The maximum absolute loss difference was 4.768e-07, and the maximum final weight relative L2 error was 3.055e-08. The comparison removes the appended zero channel before comparing differently sized checkpoints. The maximum absolute added-channel weight was 0.

| Batch | Mali im2col-pad4 reference | Max absolute loss difference | Final weight relative L2 |
|---:|---|---:|---:|
| 2 | CPU im2col-pad4 | 2.384e-07 | 2.928e-08 |
| 2 | CPU native | 2.384e-07 | 3.055e-08 |
| 2 | Mali im2col | 2.384e-07 | 1.902e-08 |
| 2 | CPU im2col | 2.384e-07 | 2.976e-08 |
| 8 | CPU im2col-pad4 | 4.768e-07 | 2.316e-08 |
| 8 | CPU native | 4.768e-07 | 2.312e-08 |
| 8 | Mali im2col | 0 | 0 |
| 8 | CPU im2col | 4.768e-07 | 2.316e-08 |
| 16 | CPU im2col-pad4 | 4.768e-07 | 2.552e-08 |
| 16 | CPU native | 4.768e-07 | 2.545e-08 |
| 16 | Mali im2col | 0 | 0 |
| 16 | CPU im2col | 4.768e-07 | 2.552e-08 |

| Batch-2 long run | Repeat | First loss departure vs CPU native | First departure vs same CPU algorithm | Final validation loss | Validation accuracy |
|---|---:|---:|---:|---:|---:|
| Round 2 cpu-native | 1 | — | — | 2.194500 | 11.72% |
| Round 2 cpu-im2col | 1 | 293 | — | 2.197088 | 10.16% |
| Round 2 mali-im2col | 1 | 295 | 362 | 2.199627 | 13.28% |
| Round 2 cpu-im2col | 2 | 293 | — | 2.197088 | 10.16% |
| Round 2 mali-im2col | 2 | 295 | 362 | 2.199627 | 13.28% |
| Round 2 cpu-native | 2 | — | — | 2.194500 | 11.72% |
| Round 2 mali-im2col | 3 | 295 | 362 | 2.199627 | 13.28% |
| Round 2 cpu-native | 3 | — | — | 2.194500 | 11.72% |
| Round 2 cpu-im2col | 3 | 293 | — | 2.197088 | 10.16% |
| Pad4 cpu-native | 1 | — | — | 2.194500 | 11.72% |
| Pad4 cpu-im2col-pad4 | 1 | 295 | — | 2.189027 | 10.94% |
| Pad4 mali-im2col-pad4 | 1 | 295 | 317 | 2.184619 | 14.06% |
| Pad4 cpu-im2col-pad4 | 2 | 295 | — | 2.189027 | 10.94% |
| Pad4 mali-im2col-pad4 | 2 | 295 | 317 | 2.184619 | 14.06% |
| Pad4 cpu-native | 2 | — | — | 2.194500 | 11.72% |
| Pad4 mali-im2col-pad4 | 3 | 295 | 317 | 2.184619 | 14.06% |
| Pad4 cpu-native | 3 | — | — | 2.194500 | 11.72% |
| Pad4 cpu-im2col-pad4 | 3 | 295 | — | 2.189027 | 10.94% |

A departure is the first update beyond the original absolute-plus-relative loss tolerance. The validation metrics use the same 128 fixed CIFAR-10 examples. These long, small-batch trajectories are sensitive to FP32 evaluation order. Both im2col devices departed early from the native-convolution reference in Round 2, and the same-algorithm pair departed later. This timing is consistent with accumulation-order sensitivity. [Round 2 same-algorithm comparisons](im2col-round2-same-algorithm.json)

## Batch 16 evolution

| Mali path | Images/s | Measurement |
|---|---:|---|
| Split-convolution workaround | 4.59 | Earlier 24 updates |
| Ungrouped convolution | 44.47 | Earlier 24 updates |
| Im2col | 62.30 | 156 updates per repeat |
| Im2col pad4 | 137.22 | 156 updates per repeat |

The isolated stem dW goes from **123.803 to 4.441 ms** over seven alternating timed calls per shape after warm-up. The full graph's corresponding per-slot median goes from **145.645 to 4.883 ms**. The on-device compiler selects `SPIRVBaseVectorize`, workgroup `[1, 16, 1]`, with tiles `[[16, 4], [1, 4], [0, 0, 4]]` for the padded stem. [Isolated timestamps](stem-dispatch-results.json) · [Complete M/N/K list and per-dispatch configuration](matmul-alignment.csv) · [Exact compiler records](codegen.json)

The seven-step batch-16 timestamp profile has a median of **76.897 ms** for summed GPU intervals and **110.949 ms** for synchronized wall time. The slot medians attributed to forward, dX, dW and other are **18.965, 32.854, 24.265 and 0.837 ms**. The difference of the per-update medians is **34.051 ms** outside the measured dispatch intervals. The residual combines query and logging effects, host work and GPU intervals between shaders. The model source, compiler and batch-16 StableHLO fingerprints match the formal run. [Profile and top five rows](dispatch16-im2col-pad4.md) · [Timing calibration](../../vit-sweep/followup/README.md#timestamp-calibration)

The isolated padded dispatch takes 2.22× the 2 ms estimate, and the batch-16 formal median is **137.22 img/s** against the 140 img/s estimate. Batch 16 reaches **71.9%** of the same-campaign CPU baseline. The trace locates the remaining GPU time in dX and dW. GPU cache behavior and the breakdown of the time outside timestamp intervals remain unmeasured.

## Matmul alignment audit

| Batch | Dispatch | M × N × K | Axis not divisible by 4 | Pipeline |
|---:|---|---|---|---|
| 2 | `main_dispatch_87_matmul_2x10x64_f32` | 2 × 10 × 64 | M N | `SPIRVSubgroupReduce` |
| 2 | `main_dispatch_97_matmul_10x64x2_f32` | 10 × 64 × 2 | M K | `SPIRVBaseVectorize` |
| 2 | `main_dispatch_98_matmul_2x64x10_f32` | 2 × 64 × 10 | M K | `SPIRVBaseVectorize` |
| 8 | `main_dispatch_87_matmul_8x10x64_f32` | 8 × 10 × 64 | N | `SPIRVSubgroupReduce` |
| 8 | `main_dispatch_97_matmul_10x64x8_f32` | 10 × 64 × 8 | M | `SPIRVBaseVectorize` |
| 8 | `main_dispatch_98_matmul_8x64x10_f32` | 8 × 64 × 10 | K | `SPIRVBaseVectorize` |
| 16 | `main_dispatch_87_matmul_16x10x64_f32` | 16 × 10 × 64 | N | `SPIRVSubgroupReduce` |
| 16 | `main_dispatch_97_matmul_10x64x16_f32` | 10 × 64 × 16 | M | `SPIRVBaseVectorize` |
| 16 | `main_dispatch_98_matmul_16x64x10_f32` | 16 × 64 × 10 | K | `SPIRVBaseVectorize` |

The full audit includes all 87 executed matmul slots, including repeats of the same executable. [Complete alignment CSV](matmul-alignment.csv)

## Files in this archive

- [codegen.json](codegen.json)
- [dispatch16-battery-after.txt](dispatch16-battery-after.txt)
- [dispatch16-battery-before.txt](dispatch16-battery-before.txt)
- [dispatch16-fingerprints.txt](dispatch16-fingerprints.txt)
- [dispatch16-im2col-pad4-stablehlo.mlir](dispatch16-im2col-pad4-stablehlo.mlir)
- [dispatch16-im2col-pad4.csv](dispatch16-im2col-pad4.csv)
- [dispatch16-im2col-pad4.json](dispatch16-im2col-pad4.json)
- [dispatch16-im2col-pad4.md](dispatch16-im2col-pad4.md)
- [dispatch16-measurement.txt](dispatch16-measurement.txt)
- [dispatch16-thermal-after.txt](dispatch16-thermal-after.txt)
- [dispatch16-thermal-before.txt](dispatch16-thermal-before.txt)
- [flow-dispatch-order.json](flow-dispatch-order.json)
- [im2col-round2-same-algorithm.json](im2col-round2-same-algorithm.json)
- [matmul-alignment.csv](matmul-alignment.csv)
- [pad4-results.json](pad4-results.json)
- [stem-battery-after.txt](stem-battery-after.txt)
- [stem-battery-before.txt](stem-battery-before.txt)
- [stem-dispatch-results.json](stem-dispatch-results.json)
- [stem-dw-27.mlir](stem-dw-27.mlir)
- [stem-dw-36.mlir](stem-dw-36.mlir)
- [stem-probe.txt](stem-probe.txt)
- [stem-thermal-after.txt](stem-thermal-after.txt)
- [stem-thermal-before.txt](stem-thermal-before.txt)
- [training-b2.mlir](training-b2.mlir)
- [training-b8.mlir](training-b8.mlir)
