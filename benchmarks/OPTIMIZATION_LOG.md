# Mali training optimization log

On the vivo Y36m, the largest training gain came from materializing the middle layer's transposed weights before its input-gradient GEMM. The packed path took **38.860 s** for 96 updates in the full suite, down from **65.247 s** with the prior gradient tuning. The following measurements cover the Mali-G57 MC2, Android 13, JAX 0.6.1, and IREE 3.11.0. The phone compiled and ran the training graphs. [Full rerun results](data/valhall-y36m/full-rerun-summary.json)

## Establish the training baseline

The ranker uses a `32 → 1024 → 1024 → 1` network, a batch of 4,096, and 12 synchronized JAX calls of eight updates. The mixed-precision path feeds FP16 inputs into GEMMs with FP32 accumulation and output. Model parameters, momentum, and loss use FP32. Reducing interlayer activation storage from FP32 to FP16 cut the probe buffer from 16 MiB to 8 MiB and improved default-tile forward time by roughly 1%. The two hidden GEMMs in the training graph already fuse bias and ReLU. [Training fixture](valhall_ranker.py) · [Activation and fusion measurements](README.md#valhall-gemm-and-activation-storage)

The first useful tile change was specific to the two large gradient contractions. `reuse-gradients` increased their workgroup from `8 × 2` to `8 × 4` and their `M × N × K` tile from `4 × 64 × 8` to `16 × 64 × 16`. The isolated backward pair dropped from **791.1 ms to 456.7 ms**. Applying the gradient tiles alone reduced training from **83.340 s to 64.441 s** in the original campaign. Applying the older `reuse` configuration to the forward path as well took **74.838 s**. Inspect the emitted executable configuration to verify a match, because this pinned SPIR-V path applies the spec through `--iree-codegen-transform-dialect-library`. [Original timings](data/valhall-y36m/results.json) · [Tuning rules](data/valhall-y36m/reuse-gradients.mlir) · [Compiler flag investigation](../pjrt/BUGS.md#the-spir-v-compiler-accepted-the-tuning-flag-and-kept-the-default-tiles)

## Follow GPU time to the kernel

Vulkan timestamp pairs around the tuned training graph measured **63.219 s** across compute dispatch intervals out of **64.282 s** of host wall time (98.35%). Copies accounted for **0.332 s**, with **0.731 s** outside the measured intervals. That last interval can include device gaps, recording, submit and wait, runtime scheduling, and socket work. CPU work can overlap GPU intervals. The result made compute the priority for this workload. [Vulkan timestamp measurements](data/valhall-y36m/training-timestamps.json)

A local copy experiment rewired the two largest state bindings to read their original device ranges. It reduced the logical payload from **8.27 MiB to 0.27 MiB per step**, with **12 to 10** copies. The 96-step means were **64.066 s** for the control and **65.187 s** for direct state reads. This result directed the next iteration toward GEMM memory access. [State copies and aliasing](README.md#training-dispatch-timestamps-and-buffer-copies)

The standalone forward GEMM compiled to **63 work registers, 50% estimated occupancy, zero spills, and FP32 arithmetic**. Mali Offline Compiler identified the load/store pipeline as the longest path. Streamline measured 65.25% FMA pipe utilization in a separate steady capture. The aggregate L2 and external-bus counters returned zero under load, leaving the DRAM bandwidth and cache hit rate unresolved. The offline load/store estimate includes accesses that can be served from cache. [Streamline and offline compiler results](data/valhall-y36m/streamline-gemm.json)

| Experiment | On-device result | Decision |
|---|---|---|
| Move FP16-to-FP32 conversion to first use | 63 registers in both variants, 111.02 to 110.06 ms, bitwise-equal output | The timing difference fell within the baseline spread. |
| Use native FP16 FMA | 32 registers and 100% estimated occupancy, 114.76 ms, 0.166% relative L2 error | Occupancy improved while runtime and error increased. |
| Enlarge the forward workgroup with direct loads | 110.65 to 107.25 ms | A modest gain on this isolated shape. |
| Load a shared B panel and synchronize within each reduction iteration | Shader-side external read beats per FMA fell 49.2%, while time rose from 107.25 to 145.85 ms | Added writes and synchronization accompanied slower execution. |

[FP16 and register experiments](data/valhall-y36m/fp16-widening.json) · [Workgroup and shared-memory experiments](data/valhall-y36m/workgroup-b-reuse.json)

The native FP16 variant narrows both operands and accumulators, so its register count reflects both changes.

## Change the input-gradient layout

For the middle layer, `dX = dY @ W.T`. The generated code originally folded the transpose into GEMM's affine map and loaded `W[n, k]`. With row-major FP16 weights and `K = 1024`, moving one output column at fixed `k` advances the weight address by `1024 × 2 = 2048` bytes. Storing the transpose as `packed_W[k, n]` reduces that stride to two bytes. Each update generates the 2 MiB FP16 transpose from that step's weights for use by the following GEMM.

In `mixed_matmul_backward()`, the benchmark's `mixed-packed` case places `jax.lax.optimization_barrier()` on `right.T` when `right.shape` is `(1024, 1024)` and the incoming gradient is `(4096, 1024)`. The flag is static for JIT compilation. This trades a transpose dispatch and temporary storage for contiguous weight reads across the output columns. [Backward implementation](valhall_ranker.py#L54-L62) · [JIT setup](valhall_ranker.py#L134-L139)

The on-device IREE executable configurations show the layout and tile changes directly. Both runs pass the same `reuse-gradients.mlir` spec. Its input-gradient rule matches the original `(n, k)` map. With `(k, n)`, the packed GEMM uses the compiler's regular forward-layout tile. The weight-gradient contraction uses its own rule. [Tuning spec](data/valhall-y36m/reuse-gradients.mlir)

| Input-gradient implementation | Right operand map | Dispatches | GEMM workgroup and `M × N × K` tile |
|---|---|---|---|
| Direct | `(n, k)` | GEMM with folded transpose | `8 × 4`, `16 × 64 × 16` |
| Packed | `(k, n)` | FP16 transpose, then GEMM | `8 × 2`, `4 × 64 × 8` |

The JAX probe timed resident operands in `direct, packed, packed, direct` order with 16 synchronized calls per trial. The per-call result fell from **563.42 ms to 120.46 ms**, including the transpose. All **4,194,304** FP32 outputs matched bit for bit and passed the FP32 NumPy reference check. [Probe samples and numerical checks](data/valhall-y36m/packed-input-gradient.json)

## Select the layout with end-to-end measurements

The standalone IREE runner screened 28 tile configurations per dense shape, then retested the three fastest per shape with 24 calls per process in forward and reverse order. That harness timed the best direct input-gradient tile at **231.30 ms**, versus **363.34 ms** for the direct configuration in the same harness. The JAX probe above measured synchronized JAX calls through PJRT and used a separate baseline. [Tile finalist measurements](data/valhall-y36m/packed-input-gradient.json)

The same changes were tested in the 16-update training graph, where fusion, intermediate buffers, and dispatch order also affect time.

| Training graph | 16 updates |
|---|---:|
| `reuse-gradients` | 11.206 s |
| Retile forward and gradients, direct weight access | 8.830 s |
| Packed weights with new forward and weight-gradient tiles | 8.264 s |
| Packed weights with new weight-gradient tile | 6.666 s |
| Packed weights with the existing `reuse-gradients` spec | **6.403 s** |

The best short run went to the 96-update ABBA check. The original Mali trials were **65.905 s and 63.237 s**, and the packed trials were **38.444 s and 38.740 s**. Mean wall time fell **40.2%**. All four runs had bitwise-identical final parameters and momentum, held-out loss **0.3545**, and NDCG@5 **0.9831**. The full suite then measured **65.247 s** for the original path, **38.860 s** for packed Mali, and **61.561 s** for mixed-precision CPU. [ABBA runs](data/valhall-y36m/packed-input-gradient.json) · [Full rerun results](data/valhall-y36m/full-rerun-summary.json)

The full suite also measured **75.41 vs 58.82 GFLOP/s** for the standalone mixed-precision GEMM on Mali and CPU respectively. The FP32 training control favored CPU at **45.197 s vs 105.895 s**. Qwen's aligned 96-token decode still favored CPU at **54.75 vs 261.83 ms/token** p50. Each result measures its own workload. [Full rerun controls](data/valhall-y36m/full-rerun-summary.json)

The subsequent nine-trial rebench compared the fastest tested configurations on each device using their median 96-update times. Packed mixed-precision Mali took **38.261 s** and FP32 CPU took **45.818 s**, giving Mali **1.20×** the CPU throughput. With mixed precision on both devices, the median wall times gave a throughput ratio of **1.64×** and the three within-round ratios ranged from **1.54× to 1.66×**. [Fresh rebench](data/valhall-y36m/rebench-results.json)

## Reproduce the selected path

Run the normal Valhall suite from the repository root. Its `reuse-gradients` and `reuse-gradients-packed` cases provide the end-to-end comparison and record compile time separately. [Runner](run_y36m.py#L170-L181) · [Android bundle command](README.md#reproduce-the-benchmarks)

```powershell
.venv/Scripts/python.exe benchmarks/run_y36m.py build/y36m-rerun --suite valhall
```

Following an ADB interruption, add `--resume` to the same command and output path. The runner checks the device and input manifest and retains successful cases. The full rerun recovered this way after the `reuse` case exited with status 255 before producing training output. Implementation commit `de78cf3` adds the packed layout and runner case. The original packed comparison is available directly in the repository. [Original packed comparison](data/valhall-y36m/packed-input-gradient.json)
