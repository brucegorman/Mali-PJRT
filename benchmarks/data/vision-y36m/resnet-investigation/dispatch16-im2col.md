# ResNet-8 im2col batch 16 dispatch distribution

Vivo Y36m, FP32, on-device IREE compilation with the bundled compiler, one discarded warm-up and 7 synchronized updates. Before launch and after exit, respectively, Android HAL CPU/GPU readings were 26.835/26.835 and 31.574/31.574 °C. Thermal status was 0/0, USB power true/true and battery temperature 24.3/24.3 °C. This is an instrumented diagnostic run with a shorter update budget than the uninstrumented throughput campaign.

Percentages divide by the sum of the 194 per-slot medians (226.966 ms). The median per-update GPU total is 225.296 ms and the median synchronized wall interval is 249.682 ms. The GPU totals are sums of recorded intervals, and explicit Vulkan buffer copies numbered zero. Shader copy dispatches are listed individually. The slot ranges for forward packing, backward folding and dW preparation are tied to the saved Flow SSA use order.

FLOPs count two operations per MAC over the matmul iteration domain in Flow. Effective counts for the twenty spatial matmuls exclude structural padding using their matching mathematical convolution in the ungrouped StableHLO reference. Both counts omit epilogues and non-matmul arithmetic. They describe the IR work, with no hardware instruction counter. dW reduction length is the nominal number of terms per output.

| Rank | Slot | Dispatch | Role / operation | ms | GPU % | Cumulative % | Nominal FLOP | Effective FLOP | Nominal GFLOP/s | Effective GFLOP/s | dW outputs | dW reduction |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 193 | `main_dispatch_192_matmul_16x27x16384_f32` | dW / spatial matmul | 145.645 | 64.170 | 64.170 | 14,155,776 | 13,572,096 | 0.097 | 0.093 | 432 | 16,384 |
| 2 | 179 | `main_dispatch_164_matmul_16x144x16384_f32` | dW / spatial matmul | 6.290 | 2.771 | 66.942 | 75,497,472 | 72,384,512 | 12.003 | 11.508 | 2,304 | 16,384 |
| 3 | 165 | `main_dispatch_164_matmul_16x144x16384_f32` | dW / spatial matmul | 5.675 | 2.501 | 69.442 | 75,497,472 | 72,384,512 | 13.303 | 12.754 | 2,304 | 16,384 |
| 4 | 180 | `main_dispatch_165_matmul_16384x144x16_f32` | dX / spatial matmul | 3.256 | 1.434 | 70.877 | 75,497,472 | 72,384,512 | 23.189 | 22.233 | — | — |
| 5 | 166 | `main_dispatch_165_matmul_16384x144x16_f32` | dX / spatial matmul | 3.251 | 1.432 | 72.309 | 75,497,472 | 72,384,512 | 23.222 | 22.264 | — | — |
| 6 | 134 | `main_dispatch_133_matmul_4096x288x32_f32` | dX / spatial matmul | 3.178 | 1.400 | 73.709 | 75,497,472 | 69,337,088 | 23.756 | 21.817 | — | — |
| 7 | 102 | `main_dispatch_101_matmul_1024x576x64_f32` | dX / spatial matmul | 3.164 | 1.394 | 75.103 | 75,497,472 | 63,438,848 | 23.859 | 20.048 | — | — |
| 8 | 101 | `main_dispatch_100_matmul_64x576x1024_f32` | dW / spatial matmul | 2.331 | 1.027 | 76.131 | 75,497,472 | 63,438,848 | 32.383 | 27.211 | 36,864 | 1,024 |
| 9 | 85 | `main_dispatch_84_matmul_1024x64x576_f32` | Forward / spatial matmul | 1.910 | 0.841 | 76.972 | 75,497,472 | 63,438,848 | 39.531 | 33.217 | — | — |
| 10 | 133 | `main_dispatch_132_matmul_32x288x4096_f32` | dW / spatial matmul | 1.879 | 0.828 | 77.800 | 75,497,472 | 69,337,088 | 40.186 | 36.907 | 9,216 | 4,096 |
| 11 | 147 | `main_dispatch_146_matmul_32x144x4096_f32` | dW / spatial matmul | 1.796 | 0.791 | 78.591 | 37,748,736 | 36,192,256 | 21.015 | 20.148 | 4,608 | 4,096 |
| 12 | 36 | `main_dispatch_35_matmul_16384x16x144_f32` | Forward / spatial matmul | 1.661 | 0.732 | 79.323 | 75,497,472 | 72,384,512 | 45.457 | 43.583 | — | — |
| 13 | 148 | `main_dispatch_147_matmul_4096x144x32_f32` | dX / spatial matmul | 1.596 | 0.703 | 80.026 | 37,748,736 | 36,192,256 | 23.651 | 22.676 | — | — |
| 14 | 24 | `main_dispatch_23_matmul_16384x16x144_f32` | Forward / spatial matmul | 1.585 | 0.698 | 80.725 | 75,497,472 | 72,384,512 | 47.632 | 45.668 | — | — |
| 15 | 116 | `main_dispatch_115_matmul_1024x288x64_f32` | dX / spatial matmul | 1.584 | 0.698 | 81.422 | 37,748,736 | 34,668,544 | 23.837 | 21.892 | — | — |
| 16 | 60 | `main_dispatch_59_matmul_4096x32x288_f32` | Forward / spatial matmul | 1.542 | 0.679 | 82.102 | 75,497,472 | 69,337,088 | 48.968 | 44.972 | — | — |
| 17 | 161 | `main_dispatch_160_matmul_32x16x4096_f32` | dW / projection/head matmul | 1.317 | 0.580 | 82.682 | 4,194,304 | 4,194,304 | 3.185 | 3.185 | 512 | 4,096 |
| 18 | 194 | `main_dispatch_193_elementwise_77360_f32` | Other / elementwise | 1.233 | 0.543 | 83.225 | — | — | — | — | — | — |
| 19 | 164 | `main_dispatch_163_elementwise_262144_f32` | dX / elementwise | 1.081 | 0.476 | 83.701 | — | — | — | — | — | — |
| 20 | 115 | `main_dispatch_114_matmul_64x288x1024_f32` | dW / spatial matmul | 1.080 | 0.476 | 84.177 | 37,748,736 | 34,668,544 | 34.965 | 32.112 | 18,432 | 1,024 |
| 21 | 158 | `main_dispatch_157_elementwise_16x33x33x16_f32` | dX / elementwise / col2im fold | 1.051 | 0.463 | 84.640 | — | — | — | — | — | — |
| 22 | 126 | `main_dispatch_125_elementwise_16x17x17x32_f32` | dX / elementwise / col2im fold | 1.044 | 0.460 | 85.100 | — | — | — | — | — | — |
| 23 | 190 | `main_dispatch_175_elementwise_16x34x34x16_f32` | dX / elementwise / col2im fold | 0.885 | 0.390 | 85.490 | — | — | — | — | — | — |
| 24 | 176 | `main_dispatch_175_elementwise_16x34x34x16_f32` | dX / elementwise / col2im fold | 0.884 | 0.389 | 85.879 | — | — | — | — | — | — |
| 25 | 12 | `main_dispatch_11_matmul_16384x16x27_f32` | Forward / spatial matmul | 0.858 | 0.378 | 86.257 | 14,155,776 | 13,572,096 | 16.507 | 15.827 | — | — |
| 26 | 48 | `main_dispatch_47_matmul_4096x32x144_f32` | Forward / spatial matmul | 0.783 | 0.345 | 86.602 | 37,748,736 | 36,192,256 | 48.206 | 46.218 | — | — |
| 27 | 73 | `main_dispatch_72_matmul_1024x64x288_f32` | Forward / spatial matmul | 0.755 | 0.333 | 86.935 | 37,748,736 | 34,668,544 | 50.014 | 45.933 | — | — |
| 28 | 112 | `main_dispatch_111_elementwise_16x10x10x64_f32` | dX / elementwise / col2im fold | 0.709 | 0.313 | 87.247 | — | — | — | — | — | — |
| 29 | 144 | `main_dispatch_143_elementwise_16x18x18x32_f32` | dX / elementwise / col2im fold | 0.656 | 0.289 | 87.536 | — | — | — | — | — | — |
| 30 | 167 | `main_dispatch_166_slow_memcpy` | dX / shader copy / col2im fold | 0.546 | 0.240 | 87.777 | — | — | — | — | — | — |
| 31 | 132 | `main_dispatch_131_elementwise_131072_f32` | dX / elementwise | 0.541 | 0.238 | 88.015 | — | — | — | — | — | — |
| 32 | 181 | `main_dispatch_166_slow_memcpy` | dX / shader copy / col2im fold | 0.470 | 0.207 | 88.222 | — | — | — | — | — | — |
| 33 | 13 | `main_dispatch_12_elementwise_262144_f32` | Forward / elementwise | 0.426 | 0.188 | 88.410 | — | — | — | — | — | — |
| 34 | 129 | `main_dispatch_128_matmul_64x32x1024_f32` | dW / projection/head matmul | 0.426 | 0.188 | 88.598 | 4,194,304 | 4,194,304 | 9.842 | 9.842 | 2,048 | 1,024 |
| 35 | 168 | `main_dispatch_167_slow_memcpy` | dX / shader copy / col2im fold | 0.423 | 0.186 | 88.784 | — | — | — | — | — | — |
| 36 | 14 | `main_dispatch_13_slow_memcpy` | Forward / shader copy / im2col pack | 0.380 | 0.168 | 88.952 | — | — | — | — | — | — |
| 37 | 3 | `main_dispatch_2_slow_memcpy` | Forward / shader copy / im2col pack | 0.370 | 0.163 | 89.115 | — | — | — | — | — | — |
| 38 | 10 | `main_dispatch_9_slow_memcpy` | Forward / shader copy / im2col pack | 0.369 | 0.163 | 89.278 | — | — | — | — | — | — |
| 39 | 8 | `main_dispatch_7_slow_memcpy` | Forward / shader copy / im2col pack | 0.368 | 0.162 | 89.440 | — | — | — | — | — | — |
| 40 | 9 | `main_dispatch_8_slow_memcpy` | Forward / shader copy / im2col pack | 0.367 | 0.162 | 89.602 | — | — | — | — | — | — |
| 41 | 11 | `main_dispatch_10_slow_memcpy` | Forward / shader copy / im2col pack | 0.366 | 0.161 | 89.763 | — | — | — | — | — | — |
| 42 | 4 | `main_dispatch_3_slow_memcpy` | Forward / shader copy / im2col pack | 0.366 | 0.161 | 89.924 | — | — | — | — | — | — |
| 43 | 182 | `main_dispatch_167_slow_memcpy` | dX / shader copy / col2im fold | 0.366 | 0.161 | 90.086 | — | — | — | — | — | — |
| 44 | 6 | `main_dispatch_5_slow_memcpy` | Forward / shader copy / im2col pack | 0.365 | 0.161 | 90.246 | — | — | — | — | — | — |
| 45 | 5 | `main_dispatch_4_slow_memcpy` | Forward / shader copy / im2col pack | 0.363 | 0.160 | 90.406 | — | — | — | — | — | — |
| 46 | 7 | `main_dispatch_6_slow_memcpy` | Forward / shader copy / im2col pack | 0.361 | 0.159 | 90.566 | — | — | — | — | — | — |
| 47 | 169 | `main_dispatch_168_slow_memcpy` | dX / shader copy / col2im fold | 0.361 | 0.159 | 90.725 | — | — | — | — | — | — |
| 48 | 15 | `main_dispatch_14_slow_memcpy` | Forward / shader copy / im2col pack | 0.349 | 0.154 | 90.878 | — | — | — | — | — | — |
| 49 | 2 | `main_dispatch_1_slow_memcpy` | Forward / shader copy / im2col pack | 0.348 | 0.153 | 91.032 | — | — | — | — | — | — |
| 50 | 61 | `main_dispatch_60_matmul_4096x32x16_f32` | Forward / projection/head matmul | 0.327 | 0.144 | 91.176 | 4,194,304 | 4,194,304 | 12.812 | 12.812 | — | — |
| 51 | 183 | `main_dispatch_168_slow_memcpy` | dX / shader copy / col2im fold | 0.319 | 0.141 | 91.317 | — | — | — | — | — | — |
| 52 | 135 | `main_dispatch_134_slow_memcpy` | dX / shader copy / col2im fold | 0.302 | 0.133 | 91.450 | — | — | — | — | — | — |
| 53 | 170 | `main_dispatch_169_slow_memcpy` | dX / shader copy / col2im fold | 0.301 | 0.133 | 91.582 | — | — | — | — | — | — |
| 54 | 136 | `main_dispatch_135_slow_memcpy` | dX / shader copy / col2im fold | 0.299 | 0.132 | 91.714 | — | — | — | — | — | — |
| 55 | 184 | `main_dispatch_169_slow_memcpy` | dX / shader copy / col2im fold | 0.298 | 0.131 | 91.845 | — | — | — | — | — | — |
| 56 | 16 | `main_dispatch_15_slow_memcpy` | Forward / shader copy / im2col pack | 0.294 | 0.129 | 91.975 | — | — | — | — | — | — |
| 57 | 192 | `main_dispatch_163_elementwise_262144_f32` | dX / elementwise | 0.293 | 0.129 | 92.104 | — | — | — | — | — | — |
| 58 | 17 | `main_dispatch_16_slow_memcpy` | Forward / shader copy / im2col pack | 0.282 | 0.124 | 92.228 | — | — | — | — | — | — |
| 59 | 162 | `main_dispatch_161_matmul_4096x16x32_f32` | dX / projection/head matmul | 0.282 | 0.124 | 92.352 | 4,194,304 | 4,194,304 | 14.882 | 14.882 | — | — |
| 60 | 18 | `main_dispatch_17_slow_memcpy` | Forward / shader copy / im2col pack | 0.270 | 0.119 | 92.471 | — | — | — | — | — | — |
| 61 | 171 | `main_dispatch_170_slow_memcpy` | dX / shader copy / col2im fold | 0.262 | 0.115 | 92.586 | — | — | — | — | — | — |
| 62 | 172 | `main_dispatch_171_slow_memcpy` | dX / shader copy / col2im fold | 0.259 | 0.114 | 92.701 | — | — | — | — | — | — |
| 63 | 22 | `main_dispatch_21_slow_memcpy` | Forward / shader copy / im2col pack | 0.258 | 0.114 | 92.814 | — | — | — | — | — | — |
| 64 | 21 | `main_dispatch_20_slow_memcpy` | Forward / shader copy / im2col pack | 0.258 | 0.114 | 92.928 | — | — | — | — | — | — |
| 65 | 20 | `main_dispatch_19_slow_memcpy` | Forward / shader copy / im2col pack | 0.257 | 0.113 | 93.042 | — | — | — | — | — | — |
| 66 | 185 | `main_dispatch_170_slow_memcpy` | dX / shader copy / col2im fold | 0.257 | 0.113 | 93.155 | — | — | — | — | — | — |
| 67 | 19 | `main_dispatch_18_slow_memcpy` | Forward / shader copy / im2col pack | 0.256 | 0.113 | 93.268 | — | — | — | — | — | — |
| 68 | 34 | `main_dispatch_21_slow_memcpy` | Forward / shader copy / im2col pack | 0.256 | 0.113 | 93.380 | — | — | — | — | — | — |
| 69 | 27 | `main_dispatch_14_slow_memcpy` | Forward / shader copy / im2col pack | 0.255 | 0.112 | 93.493 | — | — | — | — | — | — |
| 70 | 35 | `main_dispatch_22_slow_memcpy` | Forward / shader copy / im2col pack | 0.254 | 0.112 | 93.605 | — | — | — | — | — | — |
| 71 | 186 | `main_dispatch_171_slow_memcpy` | dX / shader copy / col2im fold | 0.254 | 0.112 | 93.717 | — | — | — | — | — | — |
| 72 | 163 | `main_dispatch_162_slow_memcpy` | dX / shader copy | 0.251 | 0.111 | 93.827 | — | — | — | — | — | — |
| 73 | 23 | `main_dispatch_22_slow_memcpy` | Forward / shader copy / im2col pack | 0.250 | 0.110 | 93.937 | — | — | — | — | — | — |
| 74 | 33 | `main_dispatch_20_slow_memcpy` | Forward / shader copy / im2col pack | 0.246 | 0.108 | 94.046 | — | — | — | — | — | — |
| 75 | 31 | `main_dispatch_18_slow_memcpy` | Forward / shader copy / im2col pack | 0.241 | 0.106 | 94.152 | — | — | — | — | — | — |
| 76 | 32 | `main_dispatch_19_slow_memcpy` | Forward / shader copy / im2col pack | 0.240 | 0.106 | 94.258 | — | — | — | — | — | — |
| 77 | 30 | `main_dispatch_17_slow_memcpy` | Forward / shader copy / im2col pack | 0.239 | 0.105 | 94.363 | — | — | — | — | — | — |
| 78 | 173 | `main_dispatch_172_slow_memcpy` | dX / shader copy / col2im fold | 0.239 | 0.105 | 94.469 | — | — | — | — | — | — |
| 79 | 174 | `main_dispatch_173_slow_memcpy` | dX / shader copy / col2im fold | 0.239 | 0.105 | 94.574 | — | — | — | — | — | — |
| 80 | 175 | `main_dispatch_174_slow_memcpy` | dX / shader copy / col2im fold | 0.237 | 0.105 | 94.679 | — | — | — | — | — | — |
| 81 | 187 | `main_dispatch_172_slow_memcpy` | dX / shader copy / col2im fold | 0.237 | 0.104 | 94.783 | — | — | — | — | — | — |
| 82 | 188 | `main_dispatch_173_slow_memcpy` | dX / shader copy / col2im fold | 0.234 | 0.103 | 94.886 | — | — | — | — | — | — |
| 83 | 189 | `main_dispatch_174_slow_memcpy` | dX / shader copy / col2im fold | 0.233 | 0.102 | 94.988 | — | — | — | — | — | — |
| 84 | 138 | `main_dispatch_137_slow_memcpy` | dX / shader copy / col2im fold | 0.230 | 0.101 | 95.090 | — | — | — | — | — | — |
| 85 | 137 | `main_dispatch_136_slow_memcpy` | dX / shader copy / col2im fold | 0.229 | 0.101 | 95.190 | — | — | — | — | — | — |
| 86 | 63 | `main_dispatch_62_slow_memcpy` | Forward / shader copy / im2col pack | 0.226 | 0.100 | 95.290 | — | — | — | — | — | — |
| 87 | 38 | `main_dispatch_37_slow_memcpy` | Forward / shader copy / im2col pack | 0.225 | 0.099 | 95.389 | — | — | — | — | — | — |
| 88 | 26 | `main_dispatch_13_slow_memcpy` | Forward / shader copy / im2col pack | 0.218 | 0.096 | 95.485 | — | — | — | — | — | — |
| 89 | 178 | `main_dispatch_177_elementwise_262144_f32` | dX / elementwise | 0.217 | 0.096 | 95.581 | — | — | — | — | — | — |
| 90 | 28 | `main_dispatch_15_slow_memcpy` | Forward / shader copy / im2col pack | 0.210 | 0.092 | 95.673 | — | — | — | — | — | — |
| 91 | 29 | `main_dispatch_16_slow_memcpy` | Forward / shader copy / im2col pack | 0.208 | 0.092 | 95.765 | — | — | — | — | — | — |
| 92 | 159 | `main_dispatch_158_slow_memcpy` | dX / shader copy / col2im fold | 0.188 | 0.083 | 95.847 | — | — | — | — | — | — |
| 93 | 139 | `main_dispatch_138_slow_memcpy` | dX / shader copy / col2im fold | 0.187 | 0.082 | 95.930 | — | — | — | — | — | — |
| 94 | 130 | `main_dispatch_129_matmul_1024x32x64_f32` | dX / projection/head matmul | 0.182 | 0.080 | 96.010 | 4,194,304 | 4,194,304 | 22.987 | 22.987 | — | — |
| 95 | 140 | `main_dispatch_139_slow_memcpy` | dX / shader copy / col2im fold | 0.181 | 0.080 | 96.090 | — | — | — | — | — | — |
| 96 | 25 | `main_dispatch_12_elementwise_262144_f32` | Forward / elementwise | 0.179 | 0.079 | 96.169 | — | — | — | — | — | — |
| 97 | 191 | `main_dispatch_176_slow_memcpy` | dX / shader copy / col2im fold | 0.177 | 0.078 | 96.246 | — | — | — | — | — | — |
| 98 | 86 | `main_dispatch_85_matmul_1024x64x32_f32` | Forward / projection/head matmul | 0.176 | 0.077 | 96.324 | 4,194,304 | 4,194,304 | 23.873 | 23.873 | — | — |
| 99 | 177 | `main_dispatch_176_slow_memcpy` | dX / shader copy / col2im fold | 0.174 | 0.077 | 96.401 | — | — | — | — | — | — |
| 100 | 51 | `main_dispatch_50_slow_memcpy` | Forward / shader copy / im2col pack | 0.168 | 0.074 | 96.475 | — | — | — | — | — | — |
| 101 | 50 | `main_dispatch_49_slow_memcpy` | Forward / shader copy / im2col pack | 0.162 | 0.071 | 96.546 | — | — | — | — | — | — |
| 102 | 141 | `main_dispatch_140_slow_memcpy` | dX / shader copy / col2im fold | 0.158 | 0.070 | 96.616 | — | — | — | — | — | — |
| 103 | 53 | `main_dispatch_52_slow_memcpy` | Forward / shader copy / im2col pack | 0.157 | 0.069 | 96.685 | — | — | — | — | — | — |
| 104 | 52 | `main_dispatch_51_slow_memcpy` | Forward / shader copy / im2col pack | 0.155 | 0.068 | 96.753 | — | — | — | — | — | — |
| 105 | 142 | `main_dispatch_141_slow_memcpy` | dX / shader copy / col2im fold | 0.153 | 0.068 | 96.821 | — | — | — | — | — | — |
| 106 | 143 | `main_dispatch_142_slow_memcpy` | dX / shader copy / col2im fold | 0.153 | 0.067 | 96.888 | — | — | — | — | — | — |
| 107 | 105 | `main_dispatch_104_slow_memcpy` | dX / shader copy / col2im fold | 0.149 | 0.066 | 96.954 | — | — | — | — | — | — |
| 108 | 54 | `main_dispatch_53_slow_memcpy` | Forward / shader copy / im2col pack | 0.148 | 0.065 | 97.019 | — | — | — | — | — | — |
| 109 | 80 | `main_dispatch_79_slow_memcpy` | Forward / shader copy / im2col pack | 0.145 | 0.064 | 97.083 | — | — | — | — | — | — |
| 110 | 104 | `main_dispatch_103_slow_memcpy` | dX / shader copy / col2im fold | 0.143 | 0.063 | 97.146 | — | — | — | — | — | — |
| 111 | 55 | `main_dispatch_54_slow_memcpy` | Forward / shader copy / im2col pack | 0.141 | 0.062 | 97.208 | — | — | — | — | — | — |
| 112 | 103 | `main_dispatch_102_slow_memcpy` | dX / shader copy / col2im fold | 0.139 | 0.061 | 97.270 | — | — | — | — | — | — |
| 113 | 100 | `main_dispatch_99_elementwise_16x64x64_f32` | dX / elementwise | 0.139 | 0.061 | 97.331 | — | — | — | — | — | — |
| 114 | 150 | `main_dispatch_149_slow_memcpy` | dX / shader copy / col2im fold | 0.138 | 0.061 | 97.392 | — | — | — | — | — | — |
| 115 | 56 | `main_dispatch_55_slow_memcpy` | Forward / shader copy / im2col pack | 0.138 | 0.061 | 97.452 | — | — | — | — | — | — |
| 116 | 149 | `main_dispatch_148_slow_memcpy` | dX / shader copy / col2im fold | 0.136 | 0.060 | 97.512 | — | — | — | — | — | — |
| 117 | 160 | `main_dispatch_159_transpose_4096x32_f32` | dW / transpose | 0.136 | 0.060 | 97.572 | — | — | — | — | — | — |
| 118 | 151 | `main_dispatch_150_slow_memcpy` | dX / shader copy / col2im fold | 0.135 | 0.060 | 97.632 | — | — | — | — | — | — |
| 119 | 57 | `main_dispatch_56_slow_memcpy` | Forward / shader copy / im2col pack | 0.135 | 0.059 | 97.691 | — | — | — | — | — | — |
| 120 | 58 | `main_dispatch_57_slow_memcpy` | Forward / shader copy / im2col pack | 0.135 | 0.059 | 97.751 | — | — | — | — | — | — |
| 121 | 59 | `main_dispatch_58_slow_memcpy` | Forward / shader copy / im2col pack | 0.131 | 0.058 | 97.808 | — | — | — | — | — | — |
| 122 | 127 | `main_dispatch_126_slow_memcpy` | dX / shader copy / col2im fold | 0.129 | 0.057 | 97.865 | — | — | — | — | — | — |
| 123 | 81 | `main_dispatch_80_slow_memcpy` | Forward / shader copy / im2col pack | 0.128 | 0.056 | 97.921 | — | — | — | — | — | — |
| 124 | 79 | `main_dispatch_78_slow_memcpy` | Forward / shader copy / im2col pack | 0.118 | 0.052 | 97.974 | — | — | — | — | — | — |
| 125 | 152 | `main_dispatch_151_slow_memcpy` | dX / shader copy / col2im fold | 0.118 | 0.052 | 98.025 | — | — | — | — | — | — |
| 126 | 75 | `main_dispatch_74_slow_memcpy` | Forward / shader copy / im2col pack | 0.117 | 0.052 | 98.077 | — | — | — | — | — | — |
| 127 | 78 | `main_dispatch_77_slow_memcpy` | Forward / shader copy / im2col pack | 0.115 | 0.051 | 98.128 | — | — | — | — | — | — |
| 128 | 146 | `main_dispatch_145_elementwise_131072_f32` | dX / elementwise | 0.114 | 0.050 | 98.178 | — | — | — | — | — | — |
| 129 | 76 | `main_dispatch_75_slow_memcpy` | Forward / shader copy / im2col pack | 0.112 | 0.049 | 98.227 | — | — | — | — | — | — |
| 130 | 77 | `main_dispatch_76_slow_memcpy` | Forward / shader copy / im2col pack | 0.110 | 0.049 | 98.276 | — | — | — | — | — | — |
| 131 | 49 | `main_dispatch_48_elementwise_131072_f32` | Forward / elementwise | 0.110 | 0.048 | 98.324 | — | — | — | — | — | — |
| 132 | 107 | `main_dispatch_106_slow_memcpy` | dX / shader copy / col2im fold | 0.108 | 0.048 | 98.372 | — | — | — | — | — | — |
| 133 | 110 | `main_dispatch_109_slow_memcpy` | dX / shader copy / col2im fold | 0.108 | 0.047 | 98.419 | — | — | — | — | — | — |
| 134 | 111 | `main_dispatch_110_slow_memcpy` | dX / shader copy / col2im fold | 0.107 | 0.047 | 98.467 | — | — | — | — | — | — |
| 135 | 145 | `main_dispatch_144_slow_memcpy` | dX / shader copy / col2im fold | 0.107 | 0.047 | 98.514 | — | — | — | — | — | — |
| 136 | 108 | `main_dispatch_107_slow_memcpy` | dX / shader copy / col2im fold | 0.106 | 0.047 | 98.560 | — | — | — | — | — | — |
| 137 | 109 | `main_dispatch_108_slow_memcpy` | dX / shader copy / col2im fold | 0.106 | 0.047 | 98.607 | — | — | — | — | — | — |
| 138 | 114 | `main_dispatch_113_elementwise_65536_f32` | dX / elementwise | 0.105 | 0.046 | 98.653 | — | — | — | — | — | — |
| 139 | 153 | `main_dispatch_152_slow_memcpy` | dX / shader copy / col2im fold | 0.105 | 0.046 | 98.700 | — | — | — | — | — | — |
| 140 | 106 | `main_dispatch_105_slow_memcpy` | dX / shader copy / col2im fold | 0.105 | 0.046 | 98.746 | — | — | — | — | — | — |
| 141 | 154 | `main_dispatch_153_slow_memcpy` | dX / shader copy / col2im fold | 0.091 | 0.040 | 98.786 | — | — | — | — | — | — |
| 142 | 156 | `main_dispatch_155_slow_memcpy` | dX / shader copy / col2im fold | 0.090 | 0.040 | 98.826 | — | — | — | — | — | — |
| 143 | 155 | `main_dispatch_154_slow_memcpy` | dX / shader copy / col2im fold | 0.089 | 0.039 | 98.865 | — | — | — | — | — | — |
| 144 | 128 | `main_dispatch_127_transpose_1024x64_f32` | dW / transpose | 0.089 | 0.039 | 98.904 | — | — | — | — | — | — |
| 145 | 82 | `main_dispatch_81_slow_memcpy` | Forward / shader copy / im2col pack | 0.087 | 0.038 | 98.942 | — | — | — | — | — | — |
| 146 | 84 | `main_dispatch_83_slow_memcpy` | Forward / shader copy / im2col pack | 0.086 | 0.038 | 98.980 | — | — | — | — | — | — |
| 147 | 118 | `main_dispatch_117_slow_memcpy` | dX / shader copy / col2im fold | 0.083 | 0.037 | 99.017 | — | — | — | — | — | — |
| 148 | 83 | `main_dispatch_82_slow_memcpy` | Forward / shader copy / im2col pack | 0.083 | 0.037 | 99.054 | — | — | — | — | — | — |
| 149 | 74 | `main_dispatch_73_elementwise_65536_f32` | Forward / elementwise | 0.080 | 0.035 | 99.089 | — | — | — | — | — | — |
| 150 | 119 | `main_dispatch_118_slow_memcpy` | dX / shader copy / col2im fold | 0.080 | 0.035 | 99.124 | — | — | — | — | — | — |
| 151 | 117 | `main_dispatch_116_slow_memcpy` | dX / shader copy / col2im fold | 0.079 | 0.035 | 99.159 | — | — | — | — | — | — |
| 152 | 120 | `main_dispatch_119_slow_memcpy` | dX / shader copy / col2im fold | 0.079 | 0.035 | 99.194 | — | — | — | — | — | — |
| 153 | 157 | `main_dispatch_156_slow_memcpy` | dX / shader copy / col2im fold | 0.078 | 0.034 | 99.228 | — | — | — | — | — | — |
| 154 | 121 | `main_dispatch_120_slow_memcpy` | dX / shader copy / col2im fold | 0.077 | 0.034 | 99.262 | — | — | — | — | — | — |
| 155 | 37 | `main_dispatch_36_slow_memcpy` | Forward / shader copy | 0.066 | 0.029 | 99.291 | — | — | — | — | — | — |
| 156 | 87 | `main_dispatch_86_reduction_16x64x64_f32` | Forward / reduction | 0.066 | 0.029 | 99.320 | — | — | — | — | — | — |
| 157 | 45 | `main_dispatch_44_slow_memcpy` | Forward / shader copy / im2col pack | 0.065 | 0.029 | 99.349 | — | — | — | — | — | — |
| 158 | 40 | `main_dispatch_39_slow_memcpy` | Forward / shader copy / im2col pack | 0.065 | 0.028 | 99.377 | — | — | — | — | — | — |
| 159 | 43 | `main_dispatch_42_slow_memcpy` | Forward / shader copy / im2col pack | 0.064 | 0.028 | 99.406 | — | — | — | — | — | — |
| 160 | 113 | `main_dispatch_112_slow_memcpy` | dX / shader copy / col2im fold | 0.064 | 0.028 | 99.434 | — | — | — | — | — | — |
| 161 | 122 | `main_dispatch_121_slow_memcpy` | dX / shader copy / col2im fold | 0.064 | 0.028 | 99.462 | — | — | — | — | — | — |
| 162 | 39 | `main_dispatch_38_slow_memcpy` | Forward / shader copy / im2col pack | 0.064 | 0.028 | 99.490 | — | — | — | — | — | — |
| 163 | 44 | `main_dispatch_43_slow_memcpy` | Forward / shader copy / im2col pack | 0.064 | 0.028 | 99.519 | — | — | — | — | — | — |
| 164 | 41 | `main_dispatch_40_slow_memcpy` | Forward / shader copy / im2col pack | 0.064 | 0.028 | 99.547 | — | — | — | — | — | — |
| 165 | 42 | `main_dispatch_41_slow_memcpy` | Forward / shader copy / im2col pack | 0.064 | 0.028 | 99.575 | — | — | — | — | — | — |
| 166 | 125 | `main_dispatch_124_slow_memcpy` | dX / shader copy / col2im fold | 0.063 | 0.028 | 99.602 | — | — | — | — | — | — |
| 167 | 46 | `main_dispatch_45_slow_memcpy` | Forward / shader copy / im2col pack | 0.063 | 0.028 | 99.630 | — | — | — | — | — | — |
| 168 | 123 | `main_dispatch_122_slow_memcpy` | dX / shader copy / col2im fold | 0.062 | 0.027 | 99.657 | — | — | — | — | — | — |
| 169 | 124 | `main_dispatch_123_slow_memcpy` | dX / shader copy / col2im fold | 0.061 | 0.027 | 99.684 | — | — | — | — | — | — |
| 170 | 47 | `main_dispatch_46_slow_memcpy` | Forward / shader copy / im2col pack | 0.061 | 0.027 | 99.711 | — | — | — | — | — | — |
| 171 | 67 | `main_dispatch_66_slow_memcpy` | Forward / shader copy / im2col pack | 0.059 | 0.026 | 99.737 | — | — | — | — | — | — |
| 172 | 68 | `main_dispatch_67_slow_memcpy` | Forward / shader copy / im2col pack | 0.057 | 0.025 | 99.762 | — | — | — | — | — | — |
| 173 | 131 | `main_dispatch_130_slow_memcpy` | dX / shader copy | 0.055 | 0.024 | 99.786 | — | — | — | — | — | — |
| 174 | 62 | `main_dispatch_61_slow_memcpy` | Forward / shader copy | 0.050 | 0.022 | 99.809 | — | — | — | — | — | — |
| 175 | 65 | `main_dispatch_64_slow_memcpy` | Forward / shader copy / im2col pack | 0.046 | 0.020 | 99.829 | — | — | — | — | — | — |
| 176 | 70 | `main_dispatch_69_slow_memcpy` | Forward / shader copy / im2col pack | 0.045 | 0.020 | 99.849 | — | — | — | — | — | — |
| 177 | 64 | `main_dispatch_63_slow_memcpy` | Forward / shader copy / im2col pack | 0.045 | 0.020 | 99.868 | — | — | — | — | — | — |
| 178 | 66 | `main_dispatch_65_slow_memcpy` | Forward / shader copy / im2col pack | 0.044 | 0.019 | 99.887 | — | — | — | — | — | — |
| 179 | 71 | `main_dispatch_70_slow_memcpy` | Forward / shader copy / im2col pack | 0.043 | 0.019 | 99.906 | — | — | — | — | — | — |
| 180 | 69 | `main_dispatch_68_slow_memcpy` | Forward / shader copy / im2col pack | 0.042 | 0.018 | 99.925 | — | — | — | — | — | — |
| 181 | 72 | `main_dispatch_71_slow_memcpy` | Forward / shader copy / im2col pack | 0.037 | 0.017 | 99.941 | — | — | — | — | — | — |
| 182 | 1 | `main_dispatch_0_elementwise_49152_i8xf32` | Forward / elementwise | 0.029 | 0.013 | 99.954 | — | — | — | — | — | — |
| 183 | 98 | `main_dispatch_97_matmul_10x64x16_f32` | dW / projection/head matmul | 0.016 | 0.007 | 99.961 | 20,480 | 20,480 | 1.250 | 1.250 | 640 | 16 |
| 184 | 89 | `main_dispatch_88_reduction_16x10_f32` | Other / reduction | 0.016 | 0.007 | 99.968 | — | — | — | — | — | — |
| 185 | 99 | `main_dispatch_98_matmul_16x64x10_f32` | dX / projection/head matmul | 0.015 | 0.007 | 99.975 | 20,480 | 20,480 | 1.351 | 1.351 | — | — |
| 186 | 88 | `main_dispatch_87_matmul_16x10x64_f32` | Forward / projection/head matmul | 0.013 | 0.006 | 99.981 | 20,480 | 20,480 | 1.548 | 1.548 | — | — |
| 187 | 91 | `main_dispatch_90_elementwise_16x10_f32` | Other / elementwise | 0.006 | 0.003 | 99.984 | — | — | — | — | — | — |
| 188 | 97 | `main_dispatch_96_reduction_16x10_f32` | Other / reduction | 0.006 | 0.003 | 99.986 | — | — | — | — | — | — |
| 189 | 94 | `main_dispatch_93_reduction_16_f32` | Other / reduction | 0.006 | 0.002 | 99.989 | — | — | — | — | — | — |
| 190 | 90 | `main_dispatch_89_reduction_16x10_f32` | Other / reduction | 0.005 | 0.002 | 99.991 | — | — | — | — | — | — |
| 191 | 92 | `main_dispatch_91_elementwise_broadcast_16x10_i32xf32` | Other / elementwise | 0.005 | 0.002 | 99.993 | — | — | — | — | — | — |
| 192 | 96 | `main_dispatch_95_elementwise_160_f32` | Other / elementwise | 0.005 | 0.002 | 99.996 | — | — | — | — | — | — |
| 193 | 93 | `main_dispatch_92_matvec_like_16x10_f32` | Other / loss dot/reduction | 0.005 | 0.002 | 99.998 | — | — | — | — | — | — |
| 194 | 95 | `main_dispatch_94_elementwise` | Other / elementwise | 0.005 | 0.002 | 100.000 | — | — | — | — | — | — |

## Phase totals

| Role | ms | GPU % | Matmul ms | Nominal GFLOP/s (phase) | Effective GFLOP/s (phase) | Effective GFLOP/s (matmuls only) |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 23.496 | 10.35 | 9.609 | 17.026 | 15.764 | 38.545 |
| dX | 35.498 | 15.64 | 16.508 | 10.871 | 10.052 | 21.614 |
| dW | 166.680 | 73.44 | 166.455 | 2.400 | 2.222 | 2.225 |
| Other | 1.292 | 0.57 | 0.000 | — | — | — |
| All | 226.966 | 100.00 | 192.573 | 5.225 | 4.836 | 5.700 |

The top five slots occupy **72.31%** of total slot medians. The stem dW matmul `16 × 27 × 16384` alone takes **145.645 ms (64.17%)** at **0.093 effective GFLOP/s**. Its nominal tally is 14,155,776 FLOP. Forward patch preparation totals **12.880 ms**, and the six backward slice-adjoint folding regions total **16.192 ms**. Both totals are subsets of the phase rows. GPU occupancy, issued instructions and bytes transferred inside shaders were outside this measurement.

[Raw Vulkan intervals and conditions](dispatch16-im2col.json) · [Flow IR](dispatch16-im2col-flow.mlir) · [Im2col training StableHLO](dispatch16-im2col-stablehlo.mlir) · [Ungrouped mathematical reference](resnet-b16-ungrouped-stablehlo.mlir) · [Full-precision CSV](dispatch16-im2col.csv)
