# ResNet-8 im2col comparison on the vivo Y36m

The optional ResNet-8 path lowers each spatial 3×3 convolution to SAME padding, nine ordinary or strided slices, concatenation, reshape and a matrix multiply. The projections keep their 1×1 matrix multiplies. The FP32 training exports for all three batch sizes contain zero `stablehlo.convolution` operations. Mali used the installed bundle and its default compiler directly. [Batch 2 StableHLO](im2col-b2-stablehlo.mlir) · [Batch 8 StableHLO](im2col-b8-stablehlo.mlir) · [Batch 16 StableHLO](dispatch16-im2col-stablehlo.mlir)

## Uninstrumented throughput

Each configuration ran three times. Each batch size used one fixed update count, the same initialization and the same CIFAR-10 sample sequence across devices, implementations and repeats. The order rotates across repeats and batch sizes. One warm-up update was discarded. Timed windows ranged from **11.66 to 40.78 s**. The runner waited at least 20 s, and required thermal status 0 and CPU/GPU HAL readings at or below 38 °C before each launch. Observed launch readings ranged from 27.0 to 35.2 °C and post-exit readings from 31.1 to 38.6 °C. The battery snapshot records the USB power state. Compilation, warm-up, validation and checkpoint readback are outside the timed window. [Raw trials, temperatures, fingerprints and loss curves](im2col-round2-results.json)

| Batch | Updates | CPU native, images/s | CPU im2col, images/s | Mali im2col, images/s | CPU baseline | Mali/CPU |
|---:|---:|---:|---:|---:|---|---:|
| 2 | 560 | 86.77 | 48.12 | 38.17 | cpu-native | 0.440× |
| 8 | 264 | 180.89 | 99.41 | 103.11 | cpu-native | 0.570× |
| 16 | 156 | 191.82 | 99.74 | 62.30 | cpu-native | 0.325× |

The throughput columns use the median over three repeats. The CPU baseline is the faster measured implementation for each batch. These are timing ratios. Numerical agreement over the full training horizon is reported separately below.

## Cross-algorithm comparison against CPU native convolution

The original CIFAR-10 budget used 24 updates. With the original tolerances and CPU-native FP32 parameters as reference, **6/6** CPU and Mali im2col comparisons passed. The maximum loss error was **4.768e-07** and the maximum final parameter relative L2 error was **3.09e-08**. [24-update numerical check](im2col-check24.json)

The longer windows report the first loss departure from the original tolerance and final validation metrics. The raw data retains the two sums of squares for relative L2.

| Batch | Implementation | First departure | Validation loss range | Validation accuracy range |
|---:|---|---:|---:|---:|
| 2 | cpu-im2col | 293 | 2.19709?2.19709 | 10.16%?10.16% |
| 2 | mali-im2col | 295 | 2.19963?2.19963 | 13.28%?13.28% |
| 8 | cpu-im2col | ? | 2.13694?2.13694 | 17.97%?17.97% |
| 8 | mali-im2col | ? | 2.13604?2.13604 | 17.97%?17.97% |
| 16 | cpu-im2col | ? | 2.08514?2.08514 | 21.09%?21.09% |
| 16 | mali-im2col | ? | 2.08532?2.08532 | 20.31%?20.31% |

## Same-algorithm comparison against CPU im2col

| Batch | Updates | Maximum loss difference | Maximum final weight relative L2 | First departure |
|---:|---:|---:|---:|---:|
| 2 | 560 | 0.1434 | 0.02106 | 362 |
| 8 | 264 | 0.005454 | 0.002379 | ? |
| 16 | 156 | 0.004299 | 0.001032 | ? |

Batch-2 CPU and Mali im2col departed from native convolution at nearly the same update, and the two im2col runs departed from each other later. The timings are consistent with long-horizon, small-batch sensitivity to FP32 evaluation order. [Matched pairs and squared norms](pad4/im2col-round2-same-algorithm.json)


## Batch 16 prediction and measured bottleneck

Mali im2col measured **62.30 images/s**, below the predicted 80–170 range and **41.5%** of the predicted 150 images/s. The earlier ordinary-convolution FP32 run measured **44.47 images/s** over 24 updates. The new im2col median is **1.40×** that measurement, with the longer timing budget above. [Earlier measurements](investigation-results.json)

The separate instrumented run sums to **226.97 ms** across dispatch medians. The stem weight gradient, `16 × 27 × 16384`, alone takes **145.64 ms (64.17%)** across **432 output values**. Sustaining 150 images/s would allow **106.67 ms** for the whole update. The measured stem gradient alone consumes more time than that budget. The forward patch packing and dX slice-adjoint folding total **12.88 ms** and **16.19 ms** respectively. Those dispatches account for part of the cost, with the narrow stem gradient dominating the measured gap. Its output width is 27 and its reduction length is 16,384. [Full dispatch distribution](dispatch16-im2col.md) · [Unrounded CSV](dispatch16-im2col.csv)

The stem forward matmul `16384 × 16 × 27` has the same **14,155,776 nominal FLOP** and takes **0.858 ms**. It has 262,144 independent output values with 27 terms per output. The stem dW count shows how the same arithmetic budget maps to a small output and a long reduction. [Im2col Flow IR](dispatch16-im2col-flow.mlir)

The compiler configuration dump shows that the stem dW uses `SPIRVBaseDistribute` with workgroup `[1, 16, 1]` and tile sizes `[[16, 1], [1, 1]]`. The neighboring aligned `16 × 144 × 16384` dW uses `SPIRVBaseVectorize` with workgroup `[4, 4, 1]` and tile sizes `[[16, 16], [4, 4], [0, 0, 4]]`. Only the aligned configuration specifies a K-reduction tile. The configuration difference is directly observed. Isolating the cost of width, tiling and memory behavior would require a separate controlled measurement. [Compiler configuration excerpts](dispatch16-im2col-codegen.json)

The im2col forward and dX phases, including packing and folding, take **23.50 ms** and **35.50 ms**. The earlier ordinary-convolution run spent about **80 ms** and **133 ms** on the corresponding convolution kernels alone. In the im2col trace the slice adjoints lower to shader copies and an elementwise sum. The dW phase is now **166.68 ms**, so the measured gains in forward and dX are partly offset by the weight-gradient path. [Ordinary convolution profile](dispatch16.md) · [Im2col Flow IR](dispatch16-im2col-flow.mlir)

## Conclusion: batch 16 through all four Mali paths

The spatial forward kernels rise from 4.52 to 39.81 effective GFLOP/s, and dX rises from 2.62 to 21.74. Subtracting the old 145.64 ms stem dW from the im2col profile leaves **81.32 ms of GPU intervals**. Subtracting the same interval from the round-2 uninstrumented wall time gives **111.18 ms per update, or 143.9 images/s**. This is the wall-time counterfactual behind the 150 images/s forecast, with all other work held fixed.

| Path | FP32 images/s | Measurement |
|---|---:|---|
| Split-convolution workaround | 4.59 | Earlier 24 updates |
| Ungrouped convolution | 44.47 | Earlier 24 updates |
| Im2col | 62.30 | 156 updates per repeat |
| Im2col pad4 | 137.22 | 156 updates per repeat |

The pad4 timestamp profile leaves **18.96 ms forward, 32.85 ms dX, 24.27 ms dW and 0.84 ms other** in the sum of per-slot medians. The median per-update GPU total is **76.90 ms**, with synchronized wall time **110.95 ms**. The **34.05 ms** residual belongs to the per-dispatch profile. Calibration shows that timing mode changes execution time, and the gap also includes host work and GPU intervals between shaders. [Pad4 formal trials and numerical checks](pad4/PAD4.md) · [Full timestamp profile](pad4/dispatch16-im2col-pad4.md) · [Timing calibration](../vit-sweep/followup/README.md#timestamp-calibration)
