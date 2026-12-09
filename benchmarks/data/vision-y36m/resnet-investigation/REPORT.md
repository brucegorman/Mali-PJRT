# ResNet-8 investigation on the vivo Y36m

These local experiments isolate the FP32 ResNet-8 compiler fallback. The repository and installed PJRT code remain at their prior revisions. The temporary source, raw logs, inputs, and reports are in this directory.

## Original split path

The profiler assigns a Vulkan timestamp pair to each dispatch. The results below are medians from three synchronized updates after one warm-up. Classifications use each convolution's dispatch name, output shape, and position in the JAX StableHLO graph. The graph has seven forward convolutions, seven weight-gradient convolutions, and six input-gradient convolutions. Some identically shaped operators reuse a kernel name.

| Batch | Wall ms/update | GPU intervals ms/update | Forward conv | Input-gradient conv | Weight-gradient conv | Shader copy kernels |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 361.19 | 332.85 | 82.92 | 194.23 | 50.33 | 1.50 |
| 8 | 1581.39 | 1558.42 | 386.26 | 845.38 | 299.60 | 8.72 |
| 16 | 3306.97 | 3287.90 | 806.40 | 1671.46 | 764.96 | 15.57 |

The original path runs 120 dispatches per step with no explicit Vulkan buffer copy in the timed step. At batch 16 the input-gradient convolutions account for 1.67 seconds of GPU time. From batch 2 to 16 the weight-gradient convolutions rise from 25.17 to 47.81 ms per image, accounting for 58% of the increase in GPU time per image. The shader copy kernels total about 0.5% of the batch-16 GPU intervals. The measurements attribute cost to operations and do not identify a hardware cache or bandwidth limit.

## Explicit ungrouped import

An experimental compiler shim sends the freshly exported ResNet-8 StableHLO graph through an input rewrite before calling the same on-phone IREE compiler and Vulkan target. It translates static ungrouped FP32 convolutions to named Linalg convolutions with explicit two-element stride and dilation vectors. Noncanonical dimension numbers are made explicit with transposes. The input is padded or dilated as specified by each operation. This laboratory path handles the 20 convolutions in this training graph, including the gradients, and the seven convolutions in its validation graph. The unmodified PJRT worker runs the 24-update timing.

The CPU FP32 and ungrouped Mali FP32 trials use the same initial state, sample order, and validation split as the CIFAR-10 study. Each was compiled on the phone and warmed up once. The throughput columns are images/s. The split Mali column reproduces the previous 24-update measurements. The CPU and ungrouped Mali columns are fresh measurements.

| Batch | Split Mali | Ungrouped Mali | Fresh CPU FP32 | Ungrouped/split | Ungrouped/CPU |
|---:|---:|---:|---:|---:|---:|
| 2 | 5.88 | 34.09 | 83.71 | 5.80× | 0.407× |
| 8 | 5.15 | 43.55 | 165.01 | 8.46× | 0.264× |
| 16 | 4.59 | 44.47 | 188.39 | 9.69× | 0.236× |

The ungrouped graph has 78 dispatches per profiled step. The CPU FP32 and ungrouped Mali trajectories pass the original tolerances. Across the 24-step runs the maximum absolute loss difference is 4.768e-07 and the largest final weight relative L2 difference is 3.301e-08.

## Isolated layer gradients

These checks run each derivative with resident operands and compare the outputs with the native CPU derivative. The input-gradient case is a stride-2 transition from 16 to 32 channels at 32×32 input resolution. The weight-gradient case is a stride-1 16-channel layer at the same resolution.

| Batch | Gradient | Split ms/call | Ungrouped ms/call | Split/ungrouped |
|---:|---|---:|---:|---:|
| 2 | dX | 69.73 | 11.28 | 6.18× |
| 2 | dW | 14.82 | 8.26 | 1.79× |
| 16 | dX | 494.23 | 47.66 | 10.37× |
| 16 | dW | 115.71 | 34.46 | 3.36× |

[Raw intervals and trial results](investigation-results.json) · [Temporary convolution import](explicit_conv.py) · [Profile worker build](build_trace.py) · [Reproduction runner](run_long.py)
