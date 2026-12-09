# ResNet-8 im2col pad4 batch 16 dispatch distribution

Vivo Y36m, FP32, on-device IREE compilation with the bundled compiler, one discarded warm-up and 7 synchronized updates. Before launch and after exit, respectively, Android HAL CPU/GPU readings were 27.126/27.126 and 31.115/31.115 °C. Thermal status was 0/0, USB power true/true and battery temperature 24.3/24.3 °C. This is an instrumented diagnostic run with a shorter update budget than the uninstrumented throughput campaign.

Percentages divide by the sum of the 194 per-slot medians (76.921 ms). The median per-update GPU total is 76.897 ms and the median synchronized wall interval is 110.949 ms. The GPU totals are sums of recorded intervals, and explicit Vulkan buffer copies numbered zero. Shader copy dispatches are listed individually. The slot ranges for forward packing, backward folding and dW preparation are tied to the saved Flow SSA use order.

FLOPs count two operations per MAC over the matmul iteration domain in Flow. Effective counts for the twenty spatial matmuls exclude structural padding using their matching mathematical convolution in the ungrouped StableHLO reference. Both counts omit epilogues and non-matmul arithmetic. They describe the IR work, with no hardware instruction counter. dW reduction length is the nominal number of terms per output.

| Rank | Slot | Dispatch | Role / operation | ms | GPU % | Cumulative % | Nominal FLOP | Effective FLOP | Nominal GFLOP/s | Effective GFLOP/s | dW outputs | dW reduction |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 165 | `main_dispatch_164_matmul_16x144x16384_f32` | dW / spatial matmul | 5.530 | 7.189 | 7.189 | 75,497,472 | 72,384,512 | 13.652 | 13.089 | 2,304 | 16,384 |
| 2 | 179 | `main_dispatch_164_matmul_16x144x16384_f32` | dW / spatial matmul | 5.399 | 7.019 | 14.208 | 75,497,472 | 72,384,512 | 13.984 | 13.408 | 2,304 | 16,384 |
| 3 | 193 | `main_dispatch_192_matmul_16x36x16384_f32` | dW / spatial matmul | 4.883 | 6.349 | 20.556 | 18,874,368 | 13,572,096 | 3.865 | 2.779 | 576 | 16,384 |
| 4 | 134 | `main_dispatch_133_matmul_4096x288x32_f32` | dX / spatial matmul | 3.220 | 4.187 | 24.743 | 75,497,472 | 69,337,088 | 23.444 | 21.531 | — | — |
| 5 | 102 | `main_dispatch_101_matmul_1024x576x64_f32` | dX / spatial matmul | 3.202 | 4.163 | 28.906 | 75,497,472 | 63,438,848 | 23.577 | 19.811 | — | — |
| 6 | 180 | `main_dispatch_165_matmul_16384x144x16_f32` | dX / spatial matmul | 3.184 | 4.139 | 33.045 | 75,497,472 | 72,384,512 | 23.712 | 22.734 | — | — |
| 7 | 166 | `main_dispatch_165_matmul_16384x144x16_f32` | dX / spatial matmul | 3.183 | 4.138 | 37.183 | 75,497,472 | 72,384,512 | 23.721 | 22.743 | — | — |
| 8 | 133 | `main_dispatch_132_matmul_32x288x4096_f32` | dW / spatial matmul | 1.955 | 2.541 | 39.724 | 75,497,472 | 69,337,088 | 38.624 | 35.472 | 9,216 | 4,096 |
| 9 | 101 | `main_dispatch_100_matmul_64x576x1024_f32` | dW / spatial matmul | 1.866 | 2.426 | 42.150 | 75,497,472 | 63,438,848 | 40.463 | 34.000 | 36,864 | 1,024 |
| 10 | 147 | `main_dispatch_146_matmul_32x144x4096_f32` | dW / spatial matmul | 1.709 | 2.222 | 44.372 | 37,748,736 | 36,192,256 | 22.082 | 21.172 | 4,608 | 4,096 |
| 11 | 36 | `main_dispatch_35_matmul_16384x16x144_f32` | Forward / spatial matmul | 1.686 | 2.192 | 46.564 | 75,497,472 | 72,384,512 | 44.769 | 42.923 | — | — |
| 12 | 116 | `main_dispatch_115_matmul_1024x288x64_f32` | dX / spatial matmul | 1.604 | 2.085 | 48.649 | 37,748,736 | 34,668,544 | 23.534 | 21.614 | — | — |
| 13 | 24 | `main_dispatch_23_matmul_16384x16x144_f32` | Forward / spatial matmul | 1.599 | 2.078 | 50.728 | 75,497,472 | 72,384,512 | 47.229 | 45.282 | — | — |
| 14 | 148 | `main_dispatch_147_matmul_4096x144x32_f32` | dX / spatial matmul | 1.591 | 2.068 | 52.796 | 37,748,736 | 36,192,256 | 23.725 | 22.747 | — | — |
| 15 | 60 | `main_dispatch_59_matmul_4096x32x288_f32` | Forward / spatial matmul | 1.545 | 2.008 | 54.804 | 75,497,472 | 69,337,088 | 48.880 | 44.892 | — | — |
| 16 | 85 | `main_dispatch_84_matmul_1024x64x576_f32` | Forward / spatial matmul | 1.439 | 1.870 | 56.674 | 75,497,472 | 63,438,848 | 52.474 | 44.092 | — | — |
| 17 | 161 | `main_dispatch_160_matmul_32x16x4096_f32` | dW / projection/head matmul | 1.237 | 1.608 | 58.283 | 4,194,304 | 4,194,304 | 3.390 | 3.390 | 512 | 4,096 |
| 18 | 115 | `main_dispatch_114_matmul_64x288x1024_f32` | dW / spatial matmul | 1.049 | 1.364 | 59.647 | 37,748,736 | 34,668,544 | 35.985 | 33.049 | 18,432 | 1,024 |
| 19 | 158 | `main_dispatch_157_elementwise_16x33x33x16_f32` | dX / elementwise / col2im fold | 1.024 | 1.331 | 60.978 | — | — | — | — | — | — |
| 20 | 176 | `main_dispatch_175_elementwise_16x34x34x16_f32` | dX / elementwise / col2im fold | 0.874 | 1.136 | 62.114 | — | — | — | — | — | — |
| 21 | 190 | `main_dispatch_175_elementwise_16x34x34x16_f32` | dX / elementwise / col2im fold | 0.870 | 1.131 | 63.245 | — | — | — | — | — | — |
| 22 | 48 | `main_dispatch_47_matmul_4096x32x144_f32` | Forward / spatial matmul | 0.801 | 1.041 | 64.286 | 37,748,736 | 36,192,256 | 47.132 | 45.188 | — | — |
| 23 | 194 | `main_dispatch_193_elementwise_77504_f32` | Other / elementwise | 0.789 | 1.026 | 65.312 | — | — | — | — | — | — |
| 24 | 126 | `main_dispatch_125_elementwise_16x17x17x32_f32` | dX / elementwise / col2im fold | 0.757 | 0.985 | 66.296 | — | — | — | — | — | — |
| 25 | 73 | `main_dispatch_72_matmul_1024x64x288_f32` | Forward / spatial matmul | 0.748 | 0.972 | 67.269 | 37,748,736 | 34,668,544 | 50.482 | 46.363 | — | — |
| 26 | 164 | `main_dispatch_163_elementwise_262144_f32` | dX / elementwise | 0.728 | 0.947 | 68.215 | — | — | — | — | — | — |
| 27 | 144 | `main_dispatch_143_elementwise_16x18x18x32_f32` | dX / elementwise / col2im fold | 0.582 | 0.757 | 68.973 | — | — | — | — | — | — |
| 28 | 167 | `main_dispatch_166_slow_memcpy` | dX / shader copy / col2im fold | 0.463 | 0.602 | 69.574 | — | — | — | — | — | — |
| 29 | 181 | `main_dispatch_166_slow_memcpy` | dX / shader copy / col2im fold | 0.462 | 0.600 | 70.174 | — | — | — | — | — | — |
| 30 | 12 | `main_dispatch_11_matmul_16384x16x36_f32` | Forward / spatial matmul | 0.435 | 0.566 | 70.740 | 18,874,368 | 13,572,096 | 43.374 | 31.189 | — | — |
| 31 | 129 | `main_dispatch_128_matmul_64x32x1024_f32` | dW / projection/head matmul | 0.417 | 0.542 | 71.282 | 4,194,304 | 4,194,304 | 10.055 | 10.055 | 2,048 | 1,024 |
| 32 | 112 | `main_dispatch_111_elementwise_16x10x10x64_f32` | dX / elementwise / col2im fold | 0.416 | 0.540 | 71.823 | — | — | — | — | — | — |
| 33 | 182 | `main_dispatch_167_slow_memcpy` | dX / shader copy / col2im fold | 0.398 | 0.518 | 72.340 | — | — | — | — | — | — |
| 34 | 168 | `main_dispatch_167_slow_memcpy` | dX / shader copy / col2im fold | 0.395 | 0.514 | 72.854 | — | — | — | — | — | — |
| 35 | 132 | `main_dispatch_131_elementwise_131072_f32` | dX / elementwise | 0.362 | 0.470 | 73.324 | — | — | — | — | — | — |
| 36 | 2 | `main_dispatch_1_slow_memcpy` | Forward / shader copy / im2col pack | 0.350 | 0.456 | 73.780 | — | — | — | — | — | — |
| 37 | 183 | `main_dispatch_168_slow_memcpy` | dX / shader copy / col2im fold | 0.340 | 0.442 | 74.222 | — | — | — | — | — | — |
| 38 | 169 | `main_dispatch_168_slow_memcpy` | dX / shader copy / col2im fold | 0.338 | 0.439 | 74.661 | — | — | — | — | — | — |
| 39 | 170 | `main_dispatch_169_slow_memcpy` | dX / shader copy / col2im fold | 0.300 | 0.390 | 75.051 | — | — | — | — | — | — |
| 40 | 184 | `main_dispatch_169_slow_memcpy` | dX / shader copy / col2im fold | 0.293 | 0.380 | 75.431 | — | — | — | — | — | — |
| 41 | 192 | `main_dispatch_163_elementwise_262144_f32` | dX / elementwise | 0.289 | 0.376 | 75.808 | — | — | — | — | — | — |
| 42 | 171 | `main_dispatch_170_slow_memcpy` | dX / shader copy / col2im fold | 0.261 | 0.339 | 76.146 | — | — | — | — | — | — |
| 43 | 34 | `main_dispatch_21_slow_memcpy` | Forward / shader copy / im2col pack | 0.258 | 0.335 | 76.482 | — | — | — | — | — | — |
| 44 | 186 | `main_dispatch_171_slow_memcpy` | dX / shader copy / col2im fold | 0.258 | 0.335 | 76.817 | — | — | — | — | — | — |
| 45 | 35 | `main_dispatch_22_slow_memcpy` | Forward / shader copy / im2col pack | 0.255 | 0.332 | 77.149 | — | — | — | — | — | — |
| 46 | 172 | `main_dispatch_171_slow_memcpy` | dX / shader copy / col2im fold | 0.255 | 0.332 | 77.480 | — | — | — | — | — | — |
| 47 | 185 | `main_dispatch_170_slow_memcpy` | dX / shader copy / col2im fold | 0.254 | 0.330 | 77.811 | — | — | — | — | — | — |
| 48 | 15 | `main_dispatch_14_slow_memcpy` | Forward / shader copy / im2col pack | 0.250 | 0.325 | 78.135 | — | — | — | — | — | — |
| 49 | 33 | `main_dispatch_20_slow_memcpy` | Forward / shader copy / im2col pack | 0.249 | 0.324 | 78.459 | — | — | — | — | — | — |
| 50 | 27 | `main_dispatch_14_slow_memcpy` | Forward / shader copy / im2col pack | 0.249 | 0.324 | 78.783 | — | — | — | — | — | — |
| 51 | 32 | `main_dispatch_19_slow_memcpy` | Forward / shader copy / im2col pack | 0.247 | 0.321 | 79.104 | — | — | — | — | — | — |
| 52 | 30 | `main_dispatch_17_slow_memcpy` | Forward / shader copy / im2col pack | 0.245 | 0.318 | 79.422 | — | — | — | — | — | — |
| 53 | 18 | `main_dispatch_17_slow_memcpy` | Forward / shader copy / im2col pack | 0.244 | 0.317 | 79.739 | — | — | — | — | — | — |
| 54 | 135 | `main_dispatch_134_slow_memcpy` | dX / shader copy / col2im fold | 0.244 | 0.317 | 80.056 | — | — | — | — | — | — |
| 55 | 19 | `main_dispatch_18_slow_memcpy` | Forward / shader copy / im2col pack | 0.244 | 0.317 | 80.373 | — | — | — | — | — | — |
| 56 | 21 | `main_dispatch_20_slow_memcpy` | Forward / shader copy / im2col pack | 0.244 | 0.317 | 80.690 | — | — | — | — | — | — |
| 57 | 20 | `main_dispatch_19_slow_memcpy` | Forward / shader copy / im2col pack | 0.241 | 0.314 | 81.003 | — | — | — | — | — | — |
| 58 | 22 | `main_dispatch_21_slow_memcpy` | Forward / shader copy / im2col pack | 0.241 | 0.314 | 81.317 | — | — | — | — | — | — |
| 59 | 23 | `main_dispatch_22_slow_memcpy` | Forward / shader copy / im2col pack | 0.241 | 0.313 | 81.630 | — | — | — | — | — | — |
| 60 | 31 | `main_dispatch_18_slow_memcpy` | Forward / shader copy / im2col pack | 0.240 | 0.312 | 81.942 | — | — | — | — | — | — |
| 61 | 174 | `main_dispatch_173_slow_memcpy` | dX / shader copy / col2im fold | 0.239 | 0.310 | 82.253 | — | — | — | — | — | — |
| 62 | 188 | `main_dispatch_173_slow_memcpy` | dX / shader copy / col2im fold | 0.236 | 0.307 | 82.560 | — | — | — | — | — | — |
| 63 | 189 | `main_dispatch_174_slow_memcpy` | dX / shader copy / col2im fold | 0.236 | 0.307 | 82.867 | — | — | — | — | — | — |
| 64 | 173 | `main_dispatch_172_slow_memcpy` | dX / shader copy / col2im fold | 0.235 | 0.306 | 83.172 | — | — | — | — | — | — |
| 65 | 187 | `main_dispatch_172_slow_memcpy` | dX / shader copy / col2im fold | 0.235 | 0.306 | 83.478 | — | — | — | — | — | — |
| 66 | 136 | `main_dispatch_135_slow_memcpy` | dX / shader copy / col2im fold | 0.233 | 0.303 | 83.780 | — | — | — | — | — | — |
| 67 | 175 | `main_dispatch_174_slow_memcpy` | dX / shader copy / col2im fold | 0.232 | 0.302 | 84.083 | — | — | — | — | — | — |
| 68 | 61 | `main_dispatch_60_matmul_4096x32x16_f32` | Forward / projection/head matmul | 0.225 | 0.293 | 84.375 | 4,194,304 | 4,194,304 | 18.622 | 18.622 | — | — |
| 69 | 38 | `main_dispatch_37_slow_memcpy` | Forward / shader copy / im2col pack | 0.224 | 0.292 | 84.667 | — | — | — | — | — | — |
| 70 | 26 | `main_dispatch_13_slow_memcpy` | Forward / shader copy / im2col pack | 0.222 | 0.288 | 84.955 | — | — | — | — | — | — |
| 71 | 28 | `main_dispatch_15_slow_memcpy` | Forward / shader copy / im2col pack | 0.216 | 0.281 | 85.237 | — | — | — | — | — | — |
| 72 | 178 | `main_dispatch_177_elementwise_262144_f32` | dX / elementwise | 0.216 | 0.281 | 85.517 | — | — | — | — | — | — |
| 73 | 162 | `main_dispatch_161_matmul_4096x16x32_f32` | dX / projection/head matmul | 0.215 | 0.279 | 85.796 | 4,194,304 | 4,194,304 | 19.550 | 19.550 | — | — |
| 74 | 29 | `main_dispatch_16_slow_memcpy` | Forward / shader copy / im2col pack | 0.214 | 0.278 | 86.075 | — | — | — | — | — | — |
| 75 | 17 | `main_dispatch_16_slow_memcpy` | Forward / shader copy / im2col pack | 0.210 | 0.273 | 86.348 | — | — | — | — | — | — |
| 76 | 16 | `main_dispatch_15_slow_memcpy` | Forward / shader copy / im2col pack | 0.210 | 0.272 | 86.620 | — | — | — | — | — | — |
| 77 | 14 | `main_dispatch_13_slow_memcpy` | Forward / shader copy / im2col pack | 0.198 | 0.258 | 86.878 | — | — | — | — | — | — |
| 78 | 137 | `main_dispatch_136_slow_memcpy` | dX / shader copy / col2im fold | 0.198 | 0.258 | 87.136 | — | — | — | — | — | — |
| 79 | 130 | `main_dispatch_129_matmul_1024x32x64_f32` | dX / projection/head matmul | 0.187 | 0.243 | 87.379 | 4,194,304 | 4,194,304 | 22.485 | 22.485 | — | — |
| 80 | 159 | `main_dispatch_158_slow_memcpy` | dX / shader copy / col2im fold | 0.184 | 0.239 | 87.618 | — | — | — | — | — | — |
| 81 | 25 | `main_dispatch_12_elementwise_262144_f32` | Forward / elementwise | 0.182 | 0.237 | 87.855 | — | — | — | — | — | — |
| 82 | 138 | `main_dispatch_137_slow_memcpy` | dX / shader copy / col2im fold | 0.181 | 0.235 | 88.090 | — | — | — | — | — | — |
| 83 | 177 | `main_dispatch_176_slow_memcpy` | dX / shader copy / col2im fold | 0.180 | 0.234 | 88.324 | — | — | — | — | — | — |
| 84 | 191 | `main_dispatch_176_slow_memcpy` | dX / shader copy / col2im fold | 0.178 | 0.231 | 88.555 | — | — | — | — | — | — |
| 85 | 3 | `main_dispatch_2_slow_memcpy` | Forward / shader copy / im2col pack | 0.172 | 0.223 | 88.778 | — | — | — | — | — | — |
| 86 | 4 | `main_dispatch_3_slow_memcpy` | Forward / shader copy / im2col pack | 0.161 | 0.209 | 88.987 | — | — | — | — | — | — |
| 87 | 5 | `main_dispatch_4_slow_memcpy` | Forward / shader copy / im2col pack | 0.154 | 0.201 | 89.187 | — | — | — | — | — | — |
| 88 | 139 | `main_dispatch_138_slow_memcpy` | dX / shader copy / col2im fold | 0.154 | 0.200 | 89.387 | — | — | — | — | — | — |
| 89 | 141 | `main_dispatch_140_slow_memcpy` | dX / shader copy / col2im fold | 0.152 | 0.198 | 89.585 | — | — | — | — | — | — |
| 90 | 51 | `main_dispatch_50_slow_memcpy` | Forward / shader copy / im2col pack | 0.151 | 0.196 | 89.781 | — | — | — | — | — | — |
| 91 | 7 | `main_dispatch_6_slow_memcpy` | Forward / shader copy / im2col pack | 0.150 | 0.195 | 89.976 | — | — | — | — | — | — |
| 92 | 6 | `main_dispatch_5_slow_memcpy` | Forward / shader copy / im2col pack | 0.150 | 0.195 | 90.171 | — | — | — | — | — | — |
| 93 | 63 | `main_dispatch_62_slow_memcpy` | Forward / shader copy / im2col pack | 0.149 | 0.194 | 90.365 | — | — | — | — | — | — |
| 94 | 13 | `main_dispatch_12_elementwise_262144_f32` | Forward / elementwise | 0.147 | 0.191 | 90.556 | — | — | — | — | — | — |
| 95 | 50 | `main_dispatch_49_slow_memcpy` | Forward / shader copy / im2col pack | 0.146 | 0.190 | 90.746 | — | — | — | — | — | — |
| 96 | 140 | `main_dispatch_139_slow_memcpy` | dX / shader copy / col2im fold | 0.145 | 0.189 | 90.935 | — | — | — | — | — | — |
| 97 | 8 | `main_dispatch_7_slow_memcpy` | Forward / shader copy / im2col pack | 0.143 | 0.186 | 91.121 | — | — | — | — | — | — |
| 98 | 143 | `main_dispatch_142_slow_memcpy` | dX / shader copy / col2im fold | 0.137 | 0.178 | 91.299 | — | — | — | — | — | — |
| 99 | 52 | `main_dispatch_51_slow_memcpy` | Forward / shader copy / im2col pack | 0.137 | 0.178 | 91.476 | — | — | — | — | — | — |
| 100 | 142 | `main_dispatch_141_slow_memcpy` | dX / shader copy / col2im fold | 0.136 | 0.176 | 91.653 | — | — | — | — | — | — |
| 101 | 160 | `main_dispatch_159_transpose_4096x32_f32` | dW / transpose | 0.136 | 0.176 | 91.829 | — | — | — | — | — | — |
| 102 | 11 | `main_dispatch_10_slow_memcpy` | Forward / shader copy / im2col pack | 0.135 | 0.175 | 92.004 | — | — | — | — | — | — |
| 103 | 55 | `main_dispatch_54_slow_memcpy` | Forward / shader copy / im2col pack | 0.135 | 0.175 | 92.179 | — | — | — | — | — | — |
| 104 | 53 | `main_dispatch_52_slow_memcpy` | Forward / shader copy / im2col pack | 0.134 | 0.175 | 92.354 | — | — | — | — | — | — |
| 105 | 149 | `main_dispatch_148_slow_memcpy` | dX / shader copy / col2im fold | 0.134 | 0.174 | 92.528 | — | — | — | — | — | — |
| 106 | 150 | `main_dispatch_149_slow_memcpy` | dX / shader copy / col2im fold | 0.133 | 0.173 | 92.702 | — | — | — | — | — | — |
| 107 | 54 | `main_dispatch_53_slow_memcpy` | Forward / shader copy / im2col pack | 0.132 | 0.171 | 92.873 | — | — | — | — | — | — |
| 108 | 163 | `main_dispatch_162_slow_memcpy` | dX / shader copy | 0.131 | 0.170 | 93.043 | — | — | — | — | — | — |
| 109 | 56 | `main_dispatch_55_slow_memcpy` | Forward / shader copy / im2col pack | 0.129 | 0.167 | 93.210 | — | — | — | — | — | — |
| 110 | 10 | `main_dispatch_9_slow_memcpy` | Forward / shader copy / im2col pack | 0.127 | 0.165 | 93.375 | — | — | — | — | — | — |
| 111 | 57 | `main_dispatch_56_slow_memcpy` | Forward / shader copy / im2col pack | 0.126 | 0.164 | 93.540 | — | — | — | — | — | — |
| 112 | 58 | `main_dispatch_57_slow_memcpy` | Forward / shader copy / im2col pack | 0.126 | 0.164 | 93.704 | — | — | — | — | — | — |
| 113 | 9 | `main_dispatch_8_slow_memcpy` | Forward / shader copy / im2col pack | 0.125 | 0.163 | 93.867 | — | — | — | — | — | — |
| 114 | 86 | `main_dispatch_85_matmul_1024x64x32_f32` | Forward / projection/head matmul | 0.125 | 0.162 | 94.029 | 4,194,304 | 4,194,304 | 33.575 | 33.575 | — | — |
| 115 | 59 | `main_dispatch_58_slow_memcpy` | Forward / shader copy / im2col pack | 0.124 | 0.162 | 94.191 | — | — | — | — | — | — |
| 116 | 146 | `main_dispatch_145_elementwise_131072_f32` | dX / elementwise | 0.115 | 0.150 | 94.340 | — | — | — | — | — | — |
| 117 | 127 | `main_dispatch_126_slow_memcpy` | dX / shader copy / col2im fold | 0.111 | 0.144 | 94.484 | — | — | — | — | — | — |
| 118 | 151 | `main_dispatch_150_slow_memcpy` | dX / shader copy / col2im fold | 0.109 | 0.142 | 94.626 | — | — | — | — | — | — |
| 119 | 145 | `main_dispatch_144_slow_memcpy` | dX / shader copy / col2im fold | 0.108 | 0.140 | 94.766 | — | — | — | — | — | — |
| 120 | 152 | `main_dispatch_151_slow_memcpy` | dX / shader copy / col2im fold | 0.106 | 0.138 | 94.904 | — | — | — | — | — | — |
| 121 | 49 | `main_dispatch_48_elementwise_131072_f32` | Forward / elementwise | 0.100 | 0.130 | 95.034 | — | — | — | — | — | — |
| 122 | 153 | `main_dispatch_152_slow_memcpy` | dX / shader copy / col2im fold | 0.092 | 0.120 | 95.154 | — | — | — | — | — | — |
| 123 | 155 | `main_dispatch_154_slow_memcpy` | dX / shader copy / col2im fold | 0.088 | 0.115 | 95.269 | — | — | — | — | — | — |
| 124 | 154 | `main_dispatch_153_slow_memcpy` | dX / shader copy / col2im fold | 0.088 | 0.114 | 95.383 | — | — | — | — | — | — |
| 125 | 156 | `main_dispatch_155_slow_memcpy` | dX / shader copy / col2im fold | 0.085 | 0.111 | 95.493 | — | — | — | — | — | — |
| 126 | 103 | `main_dispatch_102_slow_memcpy` | dX / shader copy / col2im fold | 0.082 | 0.106 | 95.599 | — | — | — | — | — | — |
| 127 | 107 | `main_dispatch_106_slow_memcpy` | dX / shader copy / col2im fold | 0.079 | 0.103 | 95.703 | — | — | — | — | — | — |
| 128 | 104 | `main_dispatch_103_slow_memcpy` | dX / shader copy / col2im fold | 0.079 | 0.103 | 95.805 | — | — | — | — | — | — |
| 129 | 100 | `main_dispatch_99_elementwise_16x64x64_f32` | dX / elementwise | 0.078 | 0.102 | 95.907 | — | — | — | — | — | — |
| 130 | 80 | `main_dispatch_79_slow_memcpy` | Forward / shader copy / im2col pack | 0.077 | 0.100 | 96.008 | — | — | — | — | — | — |
| 131 | 108 | `main_dispatch_107_slow_memcpy` | dX / shader copy / col2im fold | 0.076 | 0.099 | 96.107 | — | — | — | — | — | — |
| 132 | 76 | `main_dispatch_75_slow_memcpy` | Forward / shader copy / im2col pack | 0.076 | 0.099 | 96.206 | — | — | — | — | — | — |
| 133 | 157 | `main_dispatch_156_slow_memcpy` | dX / shader copy / col2im fold | 0.075 | 0.097 | 96.303 | — | — | — | — | — | — |
| 134 | 109 | `main_dispatch_108_slow_memcpy` | dX / shader copy / col2im fold | 0.073 | 0.095 | 96.398 | — | — | — | — | — | — |
| 135 | 114 | `main_dispatch_113_elementwise_65536_f32` | dX / elementwise | 0.073 | 0.095 | 96.492 | — | — | — | — | — | — |
| 136 | 106 | `main_dispatch_105_slow_memcpy` | dX / shader copy / col2im fold | 0.073 | 0.094 | 96.586 | — | — | — | — | — | — |
| 137 | 105 | `main_dispatch_104_slow_memcpy` | dX / shader copy / col2im fold | 0.071 | 0.093 | 96.679 | — | — | — | — | — | — |
| 138 | 81 | `main_dispatch_80_slow_memcpy` | Forward / shader copy / im2col pack | 0.071 | 0.092 | 96.771 | — | — | — | — | — | — |
| 139 | 111 | `main_dispatch_110_slow_memcpy` | dX / shader copy / col2im fold | 0.070 | 0.091 | 96.862 | — | — | — | — | — | — |
| 140 | 128 | `main_dispatch_127_transpose_1024x64_f32` | dW / transpose | 0.070 | 0.091 | 96.953 | — | — | — | — | — | — |
| 141 | 79 | `main_dispatch_78_slow_memcpy` | Forward / shader copy / im2col pack | 0.069 | 0.090 | 97.042 | — | — | — | — | — | — |
| 142 | 84 | `main_dispatch_83_slow_memcpy` | Forward / shader copy / im2col pack | 0.068 | 0.089 | 97.131 | — | — | — | — | — | — |
| 143 | 83 | `main_dispatch_82_slow_memcpy` | Forward / shader copy / im2col pack | 0.068 | 0.088 | 97.219 | — | — | — | — | — | — |
| 144 | 110 | `main_dispatch_109_slow_memcpy` | dX / shader copy / col2im fold | 0.068 | 0.088 | 97.307 | — | — | — | — | — | — |
| 145 | 82 | `main_dispatch_81_slow_memcpy` | Forward / shader copy / im2col pack | 0.067 | 0.088 | 97.395 | — | — | — | — | — | — |
| 146 | 37 | `main_dispatch_36_slow_memcpy` | Forward / shader copy | 0.067 | 0.087 | 97.482 | — | — | — | — | — | — |
| 147 | 39 | `main_dispatch_38_slow_memcpy` | Forward / shader copy / im2col pack | 0.066 | 0.086 | 97.568 | — | — | — | — | — | — |
| 148 | 78 | `main_dispatch_77_slow_memcpy` | Forward / shader copy / im2col pack | 0.066 | 0.086 | 97.654 | — | — | — | — | — | — |
| 149 | 77 | `main_dispatch_76_slow_memcpy` | Forward / shader copy / im2col pack | 0.066 | 0.086 | 97.740 | — | — | — | — | — | — |
| 150 | 75 | `main_dispatch_74_slow_memcpy` | Forward / shader copy / im2col pack | 0.066 | 0.085 | 97.826 | — | — | — | — | — | — |
| 151 | 40 | `main_dispatch_39_slow_memcpy` | Forward / shader copy / im2col pack | 0.065 | 0.084 | 97.910 | — | — | — | — | — | — |
| 152 | 42 | `main_dispatch_41_slow_memcpy` | Forward / shader copy / im2col pack | 0.064 | 0.083 | 97.993 | — | — | — | — | — | — |
| 153 | 46 | `main_dispatch_45_slow_memcpy` | Forward / shader copy / im2col pack | 0.063 | 0.082 | 98.075 | — | — | — | — | — | — |
| 154 | 41 | `main_dispatch_40_slow_memcpy` | Forward / shader copy / im2col pack | 0.062 | 0.081 | 98.157 | — | — | — | — | — | — |
| 155 | 47 | `main_dispatch_46_slow_memcpy` | Forward / shader copy / im2col pack | 0.062 | 0.081 | 98.237 | — | — | — | — | — | — |
| 156 | 43 | `main_dispatch_42_slow_memcpy` | Forward / shader copy / im2col pack | 0.061 | 0.080 | 98.317 | — | — | — | — | — | — |
| 157 | 45 | `main_dispatch_44_slow_memcpy` | Forward / shader copy / im2col pack | 0.061 | 0.080 | 98.397 | — | — | — | — | — | — |
| 158 | 44 | `main_dispatch_43_slow_memcpy` | Forward / shader copy / im2col pack | 0.061 | 0.079 | 98.476 | — | — | — | — | — | — |
| 159 | 113 | `main_dispatch_112_slow_memcpy` | dX / shader copy / col2im fold | 0.061 | 0.079 | 98.555 | — | — | — | — | — | — |
| 160 | 121 | `main_dispatch_120_slow_memcpy` | dX / shader copy / col2im fold | 0.060 | 0.078 | 98.633 | — | — | — | — | — | — |
| 161 | 117 | `main_dispatch_116_slow_memcpy` | dX / shader copy / col2im fold | 0.059 | 0.077 | 98.710 | — | — | — | — | — | — |
| 162 | 119 | `main_dispatch_118_slow_memcpy` | dX / shader copy / col2im fold | 0.059 | 0.077 | 98.787 | — | — | — | — | — | — |
| 163 | 118 | `main_dispatch_117_slow_memcpy` | dX / shader copy / col2im fold | 0.058 | 0.076 | 98.863 | — | — | — | — | — | — |
| 164 | 120 | `main_dispatch_119_slow_memcpy` | dX / shader copy / col2im fold | 0.057 | 0.074 | 98.937 | — | — | — | — | — | — |
| 165 | 122 | `main_dispatch_121_slow_memcpy` | dX / shader copy / col2im fold | 0.053 | 0.069 | 99.006 | — | — | — | — | — | — |
| 166 | 87 | `main_dispatch_86_reduction_16x64x64_f32` | Forward / reduction | 0.052 | 0.068 | 99.074 | — | — | — | — | — | — |
| 167 | 125 | `main_dispatch_124_slow_memcpy` | dX / shader copy / col2im fold | 0.049 | 0.064 | 99.137 | — | — | — | — | — | — |
| 168 | 123 | `main_dispatch_122_slow_memcpy` | dX / shader copy / col2im fold | 0.048 | 0.063 | 99.200 | — | — | — | — | — | — |
| 169 | 124 | `main_dispatch_123_slow_memcpy` | dX / shader copy / col2im fold | 0.047 | 0.062 | 99.262 | — | — | — | — | — | — |
| 170 | 74 | `main_dispatch_73_elementwise_65536_f32` | Forward / elementwise | 0.040 | 0.052 | 99.314 | — | — | — | — | — | — |
| 171 | 67 | `main_dispatch_66_slow_memcpy` | Forward / shader copy / im2col pack | 0.040 | 0.052 | 99.365 | — | — | — | — | — | — |
| 172 | 62 | `main_dispatch_61_slow_memcpy` | Forward / shader copy | 0.039 | 0.051 | 99.416 | — | — | — | — | — | — |
| 173 | 131 | `main_dispatch_130_slow_memcpy` | dX / shader copy | 0.038 | 0.050 | 99.466 | — | — | — | — | — | — |
| 174 | 68 | `main_dispatch_67_slow_memcpy` | Forward / shader copy / im2col pack | 0.038 | 0.050 | 99.516 | — | — | — | — | — | — |
| 175 | 71 | `main_dispatch_70_slow_memcpy` | Forward / shader copy / im2col pack | 0.038 | 0.049 | 99.565 | — | — | — | — | — | — |
| 176 | 70 | `main_dispatch_69_slow_memcpy` | Forward / shader copy / im2col pack | 0.037 | 0.049 | 99.613 | — | — | — | — | — | — |
| 177 | 64 | `main_dispatch_63_slow_memcpy` | Forward / shader copy / im2col pack | 0.037 | 0.048 | 99.662 | — | — | — | — | — | — |
| 178 | 66 | `main_dispatch_65_slow_memcpy` | Forward / shader copy / im2col pack | 0.036 | 0.047 | 99.709 | — | — | — | — | — | — |
| 179 | 72 | `main_dispatch_71_slow_memcpy` | Forward / shader copy / im2col pack | 0.035 | 0.046 | 99.755 | — | — | — | — | — | — |
| 180 | 65 | `main_dispatch_64_slow_memcpy` | Forward / shader copy / im2col pack | 0.035 | 0.046 | 99.801 | — | — | — | — | — | — |
| 181 | 69 | `main_dispatch_68_slow_memcpy` | Forward / shader copy / im2col pack | 0.035 | 0.045 | 99.845 | — | — | — | — | — | — |
| 182 | 1 | `main_dispatch_0_elementwise_49152_i8xf32` | Forward / elementwise | 0.033 | 0.043 | 99.889 | — | — | — | — | — | — |
| 183 | 98 | `main_dispatch_97_matmul_10x64x16_f32` | dW / projection/head matmul | 0.014 | 0.018 | 99.907 | 20,480 | 20,480 | 1.471 | 1.471 | 640 | 16 |
| 184 | 89 | `main_dispatch_88_reduction_16x10_f32` | Other / reduction | 0.013 | 0.016 | 99.923 | — | — | — | — | — | — |
| 185 | 88 | `main_dispatch_87_matmul_16x10x64_f32` | Forward / projection/head matmul | 0.012 | 0.016 | 99.939 | 20,480 | 20,480 | 1.696 | 1.696 | — | — |
| 186 | 99 | `main_dispatch_98_matmul_16x64x10_f32` | dX / projection/head matmul | 0.012 | 0.016 | 99.954 | 20,480 | 20,480 | 1.707 | 1.707 | — | — |
| 187 | 91 | `main_dispatch_90_elementwise_16x10_f32` | Other / elementwise | 0.005 | 0.007 | 99.961 | — | — | — | — | — | — |
| 188 | 97 | `main_dispatch_96_reduction_16x10_f32` | Other / reduction | 0.005 | 0.006 | 99.967 | — | — | — | — | — | — |
| 189 | 94 | `main_dispatch_93_reduction_16_f32` | Other / reduction | 0.004 | 0.006 | 99.973 | — | — | — | — | — | — |
| 190 | 93 | `main_dispatch_92_matvec_like_16x10_f32` | Other / loss dot/reduction | 0.004 | 0.006 | 99.979 | — | — | — | — | — | — |
| 191 | 95 | `main_dispatch_94_elementwise` | Other / elementwise | 0.004 | 0.006 | 99.984 | — | — | — | — | — | — |
| 192 | 90 | `main_dispatch_89_reduction_16x10_f32` | Other / reduction | 0.004 | 0.005 | 99.990 | — | — | — | — | — | — |
| 193 | 92 | `main_dispatch_91_elementwise_broadcast_16x10_i32xf32` | Other / elementwise | 0.004 | 0.005 | 99.995 | — | — | — | — | — | — |
| 194 | 96 | `main_dispatch_95_elementwise_160_f32` | Other / elementwise | 0.004 | 0.005 | 100.000 | — | — | — | — | — | — |

## Phase totals

| Role | ms | GPU % | Matmul ms | Nominal GFLOP/s (phase) | Effective GFLOP/s (phase) | Effective GFLOP/s (matmuls only) |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 18.965 | 24.65 | 8.614 | 21.343 | 19.530 | 42.997 |
| dX | 32.854 | 42.71 | 16.397 | 11.746 | 10.860 | 21.761 |
| dW | 24.265 | 31.55 | 24.060 | 16.681 | 15.264 | 15.395 |
| Other | 0.837 | 1.09 | 0.000 | — | — | — |
| All | 76.921 | 100.00 | 49.071 | 15.541 | 14.269 | 22.367 |

The top five slots occupy **28.91%** of total slot medians. The stem dW matmul `16 × 36 × 16384` takes **4.883 ms (6.35%)** at **2.779 effective GFLOP/s**. Its nominal tally is 18,874,368 FLOP. Forward patch preparation totals **9.691 ms**, and the six backward slice-adjoint folding regions total **14.427 ms**. Both totals are subsets of the phase rows. GPU occupancy, issued instructions and bytes transferred inside shaders were outside this measurement.

[Raw Vulkan intervals and conditions](dispatch16-im2col-pad4.json) · [Flow dispatch order](flow-dispatch-order.json) · [Im2col training StableHLO](dispatch16-im2col-pad4-stablehlo.mlir) · [Ungrouped mathematical reference](../resnet-b16-ungrouped-stablehlo.mlir) · [Full-precision CSV](dispatch16-im2col-pad4.csv)
