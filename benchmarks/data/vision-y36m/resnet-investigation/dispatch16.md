# ResNet-8 batch 16 dispatch distribution

FP32 explicit ungrouped import on the vivo Y36m, compiled on the phone. One discarded warm-up and 7 synchronized measured updates. The trace has 78 dispatch occurrences per update. The HAL CPU/GPU readings before launch were 27.034/27.034 °C and after exit were 38.637/38.637 °C. Android thermal status was 0 before and 0 after. USB power was reported as true/true, with battery level 100/100% and temperature 24.1/24.2 °C. These are run-boundary snapshots, outside individual timed updates.

`Slot` is one-based execution order. Repeated names have separate slots. Calls are sorted by their per-slot median over updates. Fractions divide by the sum of all slot medians (335.169 ms). The independent median of per-update GPU timestamp totals is 335.089 ms, and median synchronized wall time is 348.943 ms. Explicit Vulkan buffer-copy count was zero in each measured step. Shader copies appear in the table.

Nominal FLOP counts two FLOPs per MAC in the convolution or matrix-multiply iteration domain. It includes the padded and inserted zeros represented by the compiler IR. Effective FLOP excludes structurally zero input terms using the StableHLO stride, padding and dilation. It retains data-dependent zeros. For dW, the reduction column gives the nominal terms per output, which can vary after padding is removed. Fused epilogues and standalone non-contractions are outside the FLOP count. These are IR work counts. Issued shader instructions and hardware FLOPs were outside the measurement scope.

| Rank | Slot | Dispatch name | Role and operation | ms | GPU % | Cumulative % | Nominal FLOP | Effective FLOP | Nominal GFLOP/s | Effective GFLOP/s | dW output elements | dW reduction length |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49 | `main_dispatch_48_conv_16x16x16x32x3x3x64_f32` | dX / convolution | 40.200 | 11.994 | 11.994 | 150,994,944 | 34,668,544 | 3.756 | 0.862 | — | — |
| 2 | 63 | `main_dispatch_62_conv_16x32x32x16x3x3x32_f32` | dX / convolution | 30.450 | 9.085 | 21.079 | 150,994,944 | 36,192,256 | 4.959 | 1.189 | — | — |
| 3 | 72 | `main_dispatch_66_conv_16x3x3x16x16x32x32_f32` | dW / convolution | 26.662 | 7.955 | 29.034 | 75,497,472 | 72,384,512 | 2.832 | 2.715 | 2,304 | 16,384 |
| 4 | 67 | `main_dispatch_66_conv_16x3x3x16x16x32x32_f32` | dW / convolution | 26.527 | 7.915 | 36.948 | 75,497,472 | 72,384,512 | 2.846 | 2.729 | 2,304 | 16,384 |
| 5 | 56 | `main_dispatch_55_conv_16x16x16x32x3x3x32_f32` | dX / convolution | 20.359 | 6.074 | 43.023 | 75,497,472 | 69,337,088 | 3.708 | 3.406 | — | — |
| 6 | 23 | `main_dispatch_22_conv_16x8x8x64x3x3x64_f32` | Forward / convolution | 20.137 | 6.008 | 49.031 | 75,497,472 | 63,438,848 | 3.749 | 3.150 | — | — |
| 7 | 42 | `main_dispatch_41_conv_16x8x8x64x3x3x64_f32` | dX / convolution | 20.115 | 6.001 | 55.032 | 75,497,472 | 63,438,848 | 3.753 | 3.154 | — | — |
| 8 | 16 | `main_dispatch_15_conv_16x16x16x32x3x3x32_f32` | Forward / convolution | 20.064 | 5.986 | 61.019 | 75,497,472 | 69,337,088 | 3.763 | 3.456 | — | — |
| 9 | 53 | `main_dispatch_52_conv_32x3x3x32x16x16x16_f32` | dW / convolution | 13.154 | 3.924 | 64.943 | 75,497,472 | 69,337,088 | 5.740 | 5.271 | 9,216 | 4,096 |
| 10 | 39 | `main_dispatch_38_conv_64x3x3x64x16x8x8_f32` | dW / convolution | 12.805 | 3.821 | 68.764 | 75,497,472 | 63,438,848 | 5.896 | 4.954 | 36,864 | 1,024 |
| 11 | 9 | `main_dispatch_8_conv_16x32x32x16x3x3x16_f32` | Forward / convolution | 11.065 | 3.301 | 72.065 | 75,497,472 | 72,384,512 | 6.823 | 6.542 | — | — |
| 12 | 75 | `main_dispatch_74_conv_16x32x32x16x3x3x16_f32` | dX / convolution | 11.007 | 3.284 | 75.349 | 75,497,472 | 72,384,512 | 6.859 | 6.576 | — | — |
| 13 | 70 | `main_dispatch_69_conv_16x32x32x16x3x3x16_f32` | dX / convolution | 10.966 | 3.272 | 78.621 | 75,497,472 | 72,384,512 | 6.885 | 6.601 | — | — |
| 14 | 6 | `main_dispatch_5_conv_16x32x32x16x3x3x16_f32` | Forward / convolution | 10.883 | 3.247 | 81.868 | 75,497,472 | 72,384,512 | 6.937 | 6.651 | — | — |
| 15 | 20 | `main_dispatch_19_conv_16x8x8x64x3x3x32_f32` | Forward / convolution | 10.063 | 3.002 | 84.870 | 37,748,736 | 34,668,544 | 3.751 | 3.445 | — | — |
| 16 | 58 | `main_dispatch_57_conv_16x3x3x32x16x16x16_f32` | dW / convolution | 8.578 | 2.559 | 87.429 | 37,748,736 | 36,192,256 | 4.401 | 4.219 | 4,608 | 4,096 |
| 17 | 77 | `main_dispatch_76_conv_3x3x3x16x32x32x16_f32` | dW / convolution | 7.442 | 2.220 | 89.650 | 14,155,776 | 13,572,096 | 1.902 | 1.824 | 432 | 16,384 |
| 18 | 44 | `main_dispatch_43_conv_32x3x3x64x16x8x8_f32` | dW / convolution | 6.456 | 1.926 | 91.576 | 37,748,736 | 34,668,544 | 5.847 | 5.370 | 18,432 | 1,024 |
| 19 | 13 | `main_dispatch_12_conv_16x16x16x32x3x3x16_f32` | Forward / convolution | 5.674 | 1.693 | 93.269 | 37,748,736 | 36,192,256 | 6.653 | 6.378 | — | — |
| 20 | 57 | `main_dispatch_56_transpose_16x32x32x16_f32` | Other / transpose | 3.240 | 0.967 | 94.235 | — | — | — | — | — | — |
| 21 | 71 | `main_dispatch_65_transpose_16x32x32x16_f32` | Other / transpose | 2.627 | 0.784 | 95.019 | — | — | — | — | — | — |
| 22 | 3 | `main_dispatch_2_conv_16x32x32x16x3x3x3_f32` | Forward / convolution | 2.183 | 0.651 | 95.670 | 14,155,776 | 13,572,096 | 6.485 | 6.218 | — | — |
| 23 | 66 | `main_dispatch_65_transpose_16x32x32x16_f32` | Other / transpose | 2.119 | 0.632 | 96.303 | — | — | — | — | — | — |
| 24 | 65 | `main_dispatch_64_matmul_32x16x4096_f32` | dW / matmul | 1.357 | 0.405 | 96.708 | 4,194,304 | 4,194,304 | 3.090 | 3.090 | 512 | 4,096 |
| 25 | 43 | `main_dispatch_42_transpose_16x16x16x32_f32` | Other / transpose | 1.274 | 0.380 | 97.088 | — | — | — | — | — | — |
| 26 | 52 | `main_dispatch_51_transpose_16x16x16x32_f32` | Other / transpose | 1.123 | 0.335 | 97.423 | — | — | — | — | — | — |
| 27 | 78 | `main_dispatch_77_elementwise_77360_f32` | Other / elementwise | 0.885 | 0.264 | 97.687 | — | — | — | — | — | — |
| 28 | 51 | `main_dispatch_50_matmul_64x32x1024_f32` | dW / matmul | 0.631 | 0.188 | 97.876 | 4,194,304 | 4,194,304 | 6.643 | 6.643 | 2,048 | 1,024 |
| 29 | 74 | `main_dispatch_4_slow_memcpy` | Other / shader copy | 0.513 | 0.153 | 98.029 | — | — | — | — | — | — |
| 30 | 76 | `main_dispatch_75_transpose_16x32x32x3_f32` | Other / transpose | 0.444 | 0.133 | 98.161 | — | — | — | — | — | — |
| 31 | 7 | `main_dispatch_3_elementwise_262144_f32` | Other / elementwise | 0.394 | 0.117 | 98.279 | — | — | — | — | — | — |
| 32 | 5 | `main_dispatch_4_slow_memcpy` | Other / shader copy | 0.393 | 0.117 | 98.396 | — | — | — | — | — | — |
| 33 | 8 | `main_dispatch_4_slow_memcpy` | Other / shader copy | 0.391 | 0.117 | 98.512 | — | — | — | — | — | — |
| 34 | 12 | `main_dispatch_11_slow_memcpy` | Other / shader copy | 0.367 | 0.109 | 98.622 | — | — | — | — | — | — |
| 35 | 69 | `main_dispatch_4_slow_memcpy` | Other / shader copy | 0.361 | 0.108 | 98.730 | — | — | — | — | — | — |
| 36 | 4 | `main_dispatch_3_elementwise_262144_f32` | Other / elementwise | 0.350 | 0.104 | 98.834 | — | — | — | — | — | — |
| 37 | 2 | `main_dispatch_1_slow_memcpy` | Other / shader copy | 0.350 | 0.104 | 98.938 | — | — | — | — | — | — |
| 38 | 60 | `main_dispatch_59_slow_memcpy` | Other / shader copy | 0.299 | 0.089 | 99.028 | — | — | — | — | — | — |
| 39 | 55 | `main_dispatch_14_slow_memcpy` | Other / shader copy | 0.265 | 0.079 | 99.107 | — | — | — | — | — | — |
| 40 | 61 | `main_dispatch_60_matmul_4096x16x32_f32` | dX / matmul | 0.247 | 0.074 | 99.180 | 4,194,304 | 4,194,304 | 16.997 | 16.997 | — | — |
| 41 | 38 | `main_dispatch_37_transpose_16x8x8x64_f32` | Other / transpose | 0.201 | 0.060 | 99.240 | — | — | — | — | — | — |
| 42 | 47 | `main_dispatch_46_matmul_1024x32x64_f32` | dX / matmul | 0.201 | 0.060 | 99.300 | 4,194,304 | 4,194,304 | 20.907 | 20.907 | — | — |
| 43 | 15 | `main_dispatch_14_slow_memcpy` | Other / shader copy | 0.195 | 0.058 | 99.358 | — | — | — | — | — | — |
| 44 | 46 | `main_dispatch_45_slow_memcpy` | Other / shader copy | 0.194 | 0.058 | 99.416 | — | — | — | — | — | — |
| 45 | 64 | `main_dispatch_63_transpose_4096x32_f32` | Other / transpose | 0.191 | 0.057 | 99.473 | — | — | — | — | — | — |
| 46 | 19 | `main_dispatch_18_slow_memcpy` | Other / shader copy | 0.185 | 0.055 | 99.529 | — | — | — | — | — | — |
| 47 | 14 | `main_dispatch_13_elementwise_131072_f32` | Other / elementwise | 0.158 | 0.047 | 99.576 | — | — | — | — | — | — |
| 48 | 41 | `main_dispatch_21_slow_memcpy` | Other / shader copy | 0.143 | 0.043 | 99.618 | — | — | — | — | — | — |
| 49 | 50 | `main_dispatch_49_transpose_1024x64_f32` | Other / transpose | 0.129 | 0.038 | 99.657 | — | — | — | — | — | — |
| 50 | 62 | `main_dispatch_61_slow_memcpy` | Other / shader copy | 0.123 | 0.037 | 99.693 | — | — | — | — | — | — |
| 51 | 11 | `main_dispatch_10_matmul_4096x32x16_f32` | Forward / matmul | 0.120 | 0.036 | 99.729 | 4,194,304 | 4,194,304 | 34.885 | 34.885 | — | — |
| 52 | 37 | `main_dispatch_36_elementwise_16x64x64_f32` | Other / elementwise | 0.118 | 0.035 | 99.765 | — | — | — | — | — | — |
| 53 | 18 | `main_dispatch_17_matmul_1024x64x32_f32` | Forward / matmul | 0.093 | 0.028 | 99.792 | 4,194,304 | 4,194,304 | 45.025 | 45.025 | — | — |
| 54 | 40 | `main_dispatch_39_elementwise_broadcast_36864_f32` | Other / elementwise | 0.089 | 0.027 | 99.819 | — | — | — | — | — | — |
| 55 | 10 | `main_dispatch_9_slow_memcpy` | Other / shader copy | 0.085 | 0.025 | 99.844 | — | — | — | — | — | — |
| 56 | 24 | `main_dispatch_23_reduction_16x64x64_f32` | Other / reduction | 0.075 | 0.022 | 99.867 | — | — | — | — | — | — |
| 57 | 48 | `main_dispatch_47_slow_memcpy` | Other / shader copy | 0.071 | 0.021 | 99.888 | — | — | — | — | — | — |
| 58 | 22 | `main_dispatch_21_slow_memcpy` | Other / shader copy | 0.069 | 0.020 | 99.909 | — | — | — | — | — | — |
| 59 | 21 | `main_dispatch_20_elementwise_65536_f32` | Other / elementwise | 0.055 | 0.016 | 99.925 | — | — | — | — | — | — |
| 60 | 17 | `main_dispatch_16_slow_memcpy` | Other / shader copy | 0.043 | 0.013 | 99.938 | — | — | — | — | — | — |
| 61 | 45 | `main_dispatch_44_elementwise_broadcast_18432_f32` | Other / elementwise | 0.041 | 0.012 | 99.950 | — | — | — | — | — | — |
| 62 | 54 | `main_dispatch_53_elementwise_broadcast_9216_f32` | Other / elementwise | 0.021 | 0.006 | 99.956 | — | — | — | — | — | — |
| 63 | 1 | `main_dispatch_0_elementwise_49152_i8xf32` | Other / elementwise | 0.017 | 0.005 | 99.962 | — | — | — | — | — | — |
| 64 | 35 | `main_dispatch_34_matmul_10x64x16_f32` | dW / matmul | 0.015 | 0.004 | 99.966 | 20,480 | 20,480 | 1.358 | 1.358 | 640 | 16 |
| 65 | 26 | `main_dispatch_25_reduction_16x10_f32` | Other / reduction | 0.014 | 0.004 | 99.970 | — | — | — | — | — | — |
| 66 | 36 | `main_dispatch_35_matmul_16x64x10_f32` | dX / matmul | 0.014 | 0.004 | 99.974 | 20,480 | 20,480 | 1.504 | 1.504 | — | — |
| 67 | 59 | `main_dispatch_58_elementwise_broadcast_4608_f32` | Other / elementwise | 0.014 | 0.004 | 99.978 | — | — | — | — | — | — |
| 68 | 25 | `main_dispatch_24_matmul_16x10x64_f32` | Forward / matmul | 0.012 | 0.004 | 99.982 | 20,480 | 20,480 | 1.654 | 1.654 | — | — |
| 69 | 73 | `main_dispatch_67_elementwise_broadcast_2304_f32` | Other / elementwise | 0.012 | 0.004 | 99.986 | — | — | — | — | — | — |
| 70 | 68 | `main_dispatch_67_elementwise_broadcast_2304_f32` | Other / elementwise | 0.009 | 0.003 | 99.988 | — | — | — | — | — | — |
| 71 | 28 | `main_dispatch_27_elementwise_16x10_f32` | Other / elementwise | 0.005 | 0.002 | 99.990 | — | — | — | — | — | — |
| 72 | 34 | `main_dispatch_33_reduction_16x10_f32` | Other / reduction | 0.005 | 0.002 | 99.992 | — | — | — | — | — | — |
| 73 | 29 | `main_dispatch_28_elementwise_broadcast_16x10_i32xf32` | Other / elementwise | 0.005 | 0.001 | 99.993 | — | — | — | — | — | — |
| 74 | 31 | `main_dispatch_30_reduction_16_f32` | Other / reduction | 0.005 | 0.001 | 99.994 | — | — | — | — | — | — |
| 75 | 27 | `main_dispatch_26_reduction_16x10_f32` | Other / reduction | 0.005 | 0.001 | 99.996 | — | — | — | — | — | — |
| 76 | 32 | `main_dispatch_31_elementwise` | Other / elementwise | 0.005 | 0.001 | 99.997 | — | — | — | — | — | — |
| 77 | 30 | `main_dispatch_29_matvec_like_16x10_f32` | Other / loss dot/reduction | 0.005 | 0.001 | 99.999 | — | — | — | — | — | — |
| 78 | 33 | `main_dispatch_32_elementwise_160_f32` | Other / elementwise | 0.005 | 0.001 | 100.000 | — | — | — | — | — | — |

## Answers

1. The five largest dispatches occupy **43.02%** of total slot medians (144.199 ms). The two calls to the same dW shader are separate dispatches.
2. Forward convolution occupies **80.069 ms (23.89%)**, at **4.521 effective GFLOP/s**. That is about **6%** of the same phone's measured 75.41 GFLOP/s standalone mixed-precision GEMM. The GEMM uses FP16 operands and a much larger shape, so the ratio provides context across workloads and precisions. Low throughput in the generated convolution code is already a major contributor in the forward pass. The wasted dX arithmetic and long dW reductions add training-specific costs. Convolution dX with structural zeros occupies **133.098 ms (39.71%)**, including the two stride-2 dispatches at **70.650 ms (21.08%)**. Long-reduction convolution dW occupies **101.624 ms (30.32%)**. Other dispatches occupy **20.378 ms (6.08%)**, including the projection/head matrix multiplies. These shares cover the whole affected dispatches. [Standalone GEMM baseline](../../../OPTIMIZATION_LOG.md)
3. **Prediction.** Assume each convolution dX retains its measured nominal FLOP rate while eliminating the structurally zero arithmetic. Its modeled time is `sum(dX_ms × effective_FLOP / nominal_FLOP)` = **73.196 ms**. The seven forward convolutions deliver `sum(effective_FLOP) / sum(ms)` = **4.521 GFLOP/s** after unit conversion. At that effective rate, the seven convolution dW dispatches take `sum(dW_effective_FLOP) / forward_rate` = **80.069 ms**. Adding forward convolution and the remaining dispatches (**100.447 ms**) gives **253.713 ms** of modeled dispatch time, down from **335.169 ms**. Applying the same **81.456 ms** saving to the measured wall median predicts **348.943 → 267.486 ms/update**. This is a lower-end estimate of attainable speedup under the model because it leaves the slow forward path fixed and sets the dW target to that same forward rate. The estimate assumes linear scaling of dX time with arithmetic and fixed projection/head matmuls, copy kernels, and time outside dispatch intervals.

[Raw timestamps, device conditions and fingerprints](dispatch16-timestamps.json) · [Flow IR and execution order](resnet-b16-explanation-flow.mlir) · [StableHLO dimensions](resnet-b16-ungrouped-stablehlo.mlir) · [Calculation and validation](analyze_dispatch16.py) · [Full-precision CSV](dispatch16.csv)
