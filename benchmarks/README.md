# Mali benchmarks on Android

> **Superseded ratios.** The MLP Mali-to-CPU ratios on this page predate Campaign C. Those runs did not pin CPU threads per model, control background processes, or separate the effect of the GPU counter sampler. Use the [Campaign C final table](data/vision-y36m/campaign-c/FINAL_TABLE.md) for current ratios. The measurements here remain as recorded.

These benchmarks run on a vivo Y36m with a Mali-G57 MC2 GPU and Android 13. The phone compiles and executes the JAX training graph. Qwen decode offloads eligible Q4 projections through Vulkan and runs the rest of the model on the CPU. [Qwen build and data](data/qwen-y36m/SOURCE.json) · [PJRT build and data](data/valhall-y36m/results.json)

The CIFAR-10 study compares CPU and Mali training at several batch sizes for Tiny ViT, MobileNetV2-small and ResNet-8. [Vision methodology and measurements](VISION.md)

## PJRT training and matrix multiplication

The 96-step training run uses a `32 → 1024 → 1024 → 1` network and a batch size of 4,096. Every run uses the same data, initial weights, and sample order. Timing starts after one warm-up and includes execution and device synchronization. In mixed precision, the forward and backward matrix multiplications take FP16 inputs and request FP32 accumulation and output. The model parameters, optimizer state, and loss use FP32.

| Configuration | CPU, 96 steps | Mali, 96 steps |
|---|---:|---:|
| FP32 control | 62.560 s | 105.837 s |
| Mixed precision, default tiles | 63.645 s | 83.340 s |
| Mixed precision, `reuse-gradients` | — | **64.441 s** |
| Mixed precision, `reuse` in forward and backward | — | 74.838 s |

Changing only the gradient tiles cut mixed-precision Mali training time by **22.7%**. All runs reduced held-out cross-entropy from `0.9799` to `0.3545` and reached `0.9831` NDCG@5. [Training measurements](data/valhall-y36m/results.json) · [FP32 and GEMM controls](data/valhall-y36m/compute-controls.json)

The standalone GEMM runs 512 multiplications of `[4096, 1024] × [1024, 1024]` with resident FP16 inputs and FP32 output. Mali reached **63.88 GFLOP/s** (68.844 s) and the CPU reached **57.01 GFLOP/s** (77.139 s). Both outputs passed a NumPy check. [Per-block measurements](data/valhall-y36m/compute-controls.json)

### Valhall GEMM and activation storage

The probe ran the default and four tile/workgroup candidates twice in forward and reverse order. Each process reported the median of seven calls after warm-up. Both forward GEMMs use FP16 inputs. The two forward columns vary only the storage type for the ReLU result between layers. [Probe](../pjrt/smoke.py) · [Tuning candidate generator](mali_tuning.py)

| Mali configuration | Forward, FP32 activations | Forward, FP16 activations | Two backward GEMMs |
|---|---:|---:|---:|
| Default | 224.2 ms | 221.9 ms | 791.1 ms |
| `light` | 388.1 ms | 383.8 ms | 1,028.1 ms |
| `balanced` | 235.3 ms | 257.5 ms | 458.4 ms |
| `reuse` | 376.3 ms | 377.9 ms | 459.3 ms |
| `shared` | 701.3 ms | 787.6 ms | 780.3 ms |
| `reuse-gradients` | 224.3 ms | 221.9 ms | **456.7 ms** |

- **Activation storage.** In the probe, writing the ReLU result in FP16 reduced the intermediate buffer from 16 MiB to 8 MiB and cut default-tile forward time by about 1%. In the compiled training graph, the two hidden GEMMs already fuse bias and ReLU and emit FP16 activations for the next layer. Each also emits an FP32 pre-activation for backpropagation.
- **Valhall tiling.** `MALI_IREE_TUNING_SPEC` enables the selected tuning spec. It changes two matching mixed-precision gradients from `8 × 2` workgroups and `4 × 64 × 8` tiles to `8 × 4` workgroups and `16 × 64 × 16` tiles. The two backward GEMMs take about 42% less time in the probe. All four forward candidates were slower than the default. The FP32 control and standalone GEMM use the compiler's default tiles. [Compiler entry point](../pjrt/executable.c) · [Gradient tuning spec](data/valhall-y36m/reuse-gradients.mlir)
- **Dispatch count.** The on-device IREE compiler emits 21 compute dispatches and 12 buffer copies per optimizer step in both the default and gradient-tuned graphs. The count comes from the generated HAL loop.

### Training dispatch timestamps and buffer copies

With `reuse-gradients`, the 96-step workload ran as 12 JAX executions of eight steps each. The control used the same worker without timestamp collection and took **63.851 s**. The instrumented pass used Vulkan timestamp pairs around compute dispatches and buffer copies. Each host measurement spans a JAX call and `block_until_ready()`.

| Interval in the instrumented pass | Total | Share of wall time |
|---|---:|---:|
| Host wall time across 12 executions | 64.282 s | 100% |
| 2,016 compute dispatch timestamp intervals | 63.219 s | 98.35% |
| 1,152 buffer copy timestamp intervals | 0.332 s | 0.52% |
| Wall time outside the timestamp pairs | 0.731 s | 1.14% |

Subtracting compute intervals alone leaves **1.063 s**, which includes the timed copies. The remaining time can include command recording, synchronization, device gaps, JAX and worker scheduling, and socket traffic. Some CPU and GPU work can overlap. Timestamp insertion also changes scheduling, so this breakdown does not measure exclusive IPC costs or hardware utilization. Both runs reached `0.3545` held-out cross-entropy and `0.9831` NDCG@5. [Per-execution timings](data/valhall-y36m/training-timestamps.json)

For an estimate of time outside GPU execution, bracket the entire invocation with one timestamp pair and compare against matched wall-only runs. Per-dispatch timestamps are for attribution within an instrumented workload, and the wall residual can contain both instrumentation effects and gaps between GPU operations. Dependent-dispatch calibration measures how the timing mode changes wall latency. [Timestamp calibration and ABBA results](data/vision-y36m/vit-sweep/followup/README.md)

The 12 copies per step move the FP32 parameter and momentum buffers into the graph's transient allocation. Their logical payload is **8.27 MiB per step**. The two 4 MiB moves account for about 97% of the payload. CPU and GPU share physical memory on the Y36m, but these commands already move data between device buffer ranges. The compiler needs a lifetime and aliasing proof to remove them.

Adding JAX `donate_argnums=(0,)` generated 12 `tf.aliasing_output` annotations. The pinned IREE compiler still emitted all 12 copies with the same sizes. A compiler-level experiment can keep the original state read-only and have the update kernels write the next state directly into alternate GPU ranges. Actual aliasing of caller-provided state would also require the backend and the caller to agree that the donated contents may be overwritten.

```powershell
.venv/Scripts/python.exe benchmarks/profile_valhall.py build/y36m-training-profile
```

### Standalone GEMM profiling

A separate Streamline capture repeated the 512-call Mali GEMM in **58.096 s** at **75.70 GFLOP/s**. Across 57 steady one-second bins, FMA pipe utilization was **65.25%**, and **99.994%** of warps used the full register allocation. Shader-side load/store read beats were nonzero. The L2 lookup and aggregate external-bus counters returned zero under load, so this capture leaves the cache hit rate and DRAM bandwidth unresolved. [Counter totals and sample selection](data/valhall-y36m/streamline-gemm.json)

Mali Offline Compiler 2026.5.0 reported **63 work registers**, **50% estimated occupancy**, **zero spill bytes**, and **0% 16-bit arithmetic** for the standalone GEMM shader. Its longest-path estimate identified the load/store pipe as the limiting shader pipeline. That estimate covers the shader's load/store work, which can include accesses served by cache. [Offline shader analysis](data/valhall-y36m/streamline-gemm.json)

### FP16 widening and register pressure

On the Y36m, four variants ran the same `M=4096, N=1024, K=1024` GEMM with resident FP16 inputs. Each variant ran in two processes, with 24 synchronous calls per process. The table reports the median of the two process means. Register counts and occupancy estimates come from Mali Offline Compiler 2026.5.0.

| Variant | Work registers | Estimated occupancy | Phone time per call |
|---|---:|---:|---:|
| Default `4 × 64 × 8` tile, FP32 FMA | 63 | 50% | 111.02 ms |
| Same shader, widening moved to first use | 63 | 50% | 110.06 ms |
| Same tile, FP16 FMA and separate FP32 output conversion | 32 | 100% | 114.76 ms |
| Smaller `2 × 32 × 8` tile, FP32 FMA | 25 | 100% | 385.80 ms |

The original SPIR-V widens FP16 values before FP32 vector FMA. Moving all 20 conversions to first use left the register count unchanged and produced bitwise-identical output. The timing difference was within the spread of the two baseline runs. Native FP16 FMA narrows both operands and accumulators, so this comparison cannot attribute the register reduction to operand packing alone. Its output differed from the FP32 FMA baseline by **0.166% relative L2 error**. The smaller FP32 tile also matched the baseline bit for bit.

A CPU simulation on a `32 × 128` output slice used FP16 FMA within each reduction segment and summed the partial results in FP32. Reducing the segment from 1,024 to 64 terms brought relative L2 error down from **0.467% to 0.121%** against an FP64 reference. The segment experiment measured numerical error on CPU. Mali timing and register usage for that variant remain open. [Timings, compiler reports, and numerical comparisons](data/valhall-y36m/fp16-widening.json)

### Workgroup size and B-panel reuse

The standalone `4096 × 1024 × 1024` GEMM used resident FP16 inputs, FP32 FMA, a `2 × 8` output tile per thread, and eight reduction terms per loop iteration. Six fresh processes ran in `A, B, C, C, B, A` order. Each process timed 32 synchronous calls after warm-up. The table reports the median of two process means.

| Variant | Workgroup | Output tile | Work registers | Per-call time |
|---|---:|---:|---:|---:|
| A. Direct loads | `8 × 2` | `4 × 64` | 63 | 110.65 ms |
| B. Larger workgroup, direct loads | `8 × 4` | `8 × 64` | 63 | **107.25 ms** |
| C. Larger workgroup, shared B only | `8 × 4` | `8 × 64` | 62 | 145.85 ms |

Variant C substitutes only the shader in B's IREE executable. Each 32-thread workgroup loads a 1 KiB packed B panel cooperatively. Two barriers per reduction iteration protect publication and reuse of that panel. The A loads and FP32 FMA sequence stay the same. B and C both matched all 4,194,304 FP32 outputs of A bit for bit.

B took **3.1% less time** than A. C took **36.0% more time** than B. Mali Offline Compiler estimated 50% occupancy and zero stack spills for all three. Its longest-path load/store estimate was 1,280 cycles for A and B. It left the longest-path estimate unavailable for C.

In separate Streamline captures, B reduced shader-side L2 read beats per FMA instruction by **16.7%** relative to A. C reduced shader-side external read beats per FMA instruction by **49.2%** relative to B, while adding full-width load/store writes and increasing full-width read cycles per FMA instruction. The aggregate bus and L2 lookup counters returned zero, leaving DRAM traffic unmeasured. These results cover one standalone forward GEMM shape. [Timing and counter data](data/valhall-y36m/workgroup-b-reuse.json)

### Packed weights for the input-gradient GEMM

The optimization log traces the decisions from the original training profile through the emitted operand layout and full-suite rerun. [Training optimization log](OPTIMIZATION_LOG.md)

The middle layer computes the input gradient as `dY @ W.T`. Folding that transpose into the contraction makes adjacent output columns read weights from different rows. The `mixed-packed` case inserts a JAX optimization barrier after `W.T` for the `4096 × 1024 × 1024` gradient only. On-device IREE emits a separate 2 MiB FP16 transpose and then a GEMM with a contiguous right-hand operand along the output columns. FP32 accumulation and optimizer state use the same precision in both cases. [Training fixture](valhall_ranker.py)

On the Y36m, the isolated JAX input-gradient probe used resident operands, two trials of 16 synchronized calls per case in ABBA order, and the same tuning spec in both cases. The median of the two trial means was **563.42 ms** for the direct contraction and **120.46 ms** with packing, including the transpose. All 4,194,304 outputs matched bit for bit and passed the FP32 NumPy comparison.

An IREE runner screened 28 tile configurations per dense shape and retested the three fastest per shape with 24 calls per process in forward and reverse order. The best isolated forward, input-gradient and weight-gradient tiles took 96.58, 231.30 and 98.21 ms, respectively, versus 110.25, 363.34 and 111.19 ms with `reuse-gradients`. In the separate 16-step training screen, packing alone took **6.403 s**, the new weight-gradient tile with packing took **6.666 s**, and adding the new forward tile took **8.264 s**. Retiling all three contractions with direct weight access took **8.830 s**. The original training control took **11.206 s**. The full training comparison uses the existing `reuse-gradients` spec with packing enabled for the selected run.

The full 96-step training comparison ran in ABBA order in fresh processes. After compilation and one untimed warm-up, each run timed 12 synchronized calls of eight updates each. The original and packed variants used the same input data, initialization, sample order and IREE tuning spec.

| Mali configuration | 96-step trials | Mean |
|---|---:|---:|
| `reuse-gradients` | 65.905 s, 63.237 s | 64.571 s |
| `reuse-gradients` with packed input-gradient weights | 38.444 s, 38.740 s | **38.592 s** |

Packing cut mean training time by **40.2%**. A subsequent mixed-precision CPU run on the same phone took **57.601 s**, giving the packed Mali path **1.49×** the throughput of the CPU at the same precision. Mixed precision is not the fastest CPU configuration. Against FP32, the fastest tested CPU configuration, the fresh rebench measured **1.20×**. [Best configuration on each device](#repeat-the-cpu-and-packed-mali-controls) Each GPU run reached held-out cross-entropy **0.3545** and NDCG@5 **0.9831**. The final weights and momentum matched bit for bit across all four GPU runs. [Trial timings and numerical checks](data/valhall-y36m/packed-input-gradient.json)

CPU wall times varied across campaigns. The original and full-suite FP32 CPU runs took **62.560 s** and **45.197 s**. Mixed-precision CPU took **63.645 s** in the original campaign, **57.601 s** in the packed ABBA campaign, and **61.561 s** in the full rerun. The **1.49×** result uses **57.601 ÷ 38.592** within the packed ABBA campaign. The full rerun's **61.561 ÷ 38.860** gives **1.58×**. Both ratios compare mixed precision on both devices. Use same-campaign CPU controls when quoting a ratio, and use the fastest tested CPU configuration for a cross-device comparison. [Original controls](data/valhall-y36m/compute-controls.json) · [Full-suite rerun](data/valhall-y36m/full-rerun-summary.json)

## Qwen Q4 decode

The model uses Q4_0 weights. The Mali projections use Q8_0 inputs, integer products, and FP32 scaling and accumulation. With shader profiling disabled, the 96-token run measured a steady-state p50 of **56.38 ms/token** on the CPU and **259.19 ms/token** on Mali hybrid. All 14,585,856 teacher-forced logits matched bit for bit. [96-token measurements](data/qwen-y36m/shape-profile/long-aligned/compare.json)

| Figure | Measurement |
|---|---|
| [Per-token latency and cold start](figures/qwen-decode.png) | Matched 96-token runs showing time to first token, the first decode interval, and steady-state latency. |
| [Weight and activation layouts](figures/qwen-layouts.png) | Two ABBA comparisons that isolate Q4 weight alignment and Q8 activation alignment. |
| [Time by projection shape](figures/qwen-projections.png) | Shader, submission, and host call time in the profiled 24-token run. |
| [Kernels with real weights](figures/qwen-kernels.png) | GPU time for separate FP32 dequantization and fused GEMV with shared-memory and subgroup reductions. |

Q4 weight alignment reduced steady-state p50 from `353.54` to `315.36 ms/token`. In a separate ABBA comparison, Q8 activation alignment reduced it from `314.36` to `260.88 ms/token`. Both prompt-level comparisons and CPU fallback with the shader unavailable passed. [Q4 weight results](data/qwen-y36m/weight-layout) · [Q8 activation results](data/qwen-y36m/activation-layout) · [Correctness checks](data/qwen-y36m/verified)

## Reproduce the benchmarks

Run the Windows bootstrap and install `requirements.txt`. Set `JAX_MALI_PHONE_DIR` or pass `--phone-root` for a phone workspace outside the default path. The Qwen suite also needs a `mali-q4-decode` checkout with its pinned GGUF. Pass `--qwen-repo` when it is outside the default sibling directory. [Host build](../README.md#build-and-test-from-source) · [Phone setup](../pjrt/README.md)

```powershell
.venv/Scripts/python.exe benchmarks/run_y36m.py build/y36m-rerun
python benchmarks/plot_qwen.py --qwen-results build/y36m-rerun/qwen --out build/y36m-rerun/figures
```

Use `--suite qwen` or `--suite valhall` to run one suite. Valhall's `--resume` reuses successful runs when the device, bundle, and tuning specs match. To rebuild the four figures from the checked-in data, run `python benchmarks/plot_qwen.py`. [Benchmark runner](run_y36m.py)

The Valhall suite records the packed run as `reuse-gradients-packed`. To run it directly with an installed Android bundle, substitute the bundle's installation path in the final command. [Android bundle installation](../README.md#install-the-offline-android-bundle)

```powershell
adb push benchmarks/valhall_ranker.py benchmarks/data/valhall-y36m/reuse-gradients.mlir /data/local/tmp/
adb shell 'MALI_IREE_TUNING_SPEC=/data/local/tmp/reuse-gradients.mlir /data/local/tmp/jax-mali-android-arm64/mali-python /data/local/tmp/valhall_ranker.py mali client mixed-packed'
```

Use `--suite power` or the standalone collector for power measurements. Whole-phone energy at the battery requires a valid discharge window. An external meter can record power separately. [Power collector](capture_power.py) · [Energy plots](plot_energy.py)

### Repeat the CPU and packed Mali controls

The rebench builds a clean checkout, verifies the fresh package hashes on the phone, and rotates FP32 CPU, mixed-precision CPU, and packed Mali over three rounds. Every trial starts with the internal display off after at least 30 seconds of cooldown. The script requires CPU, GPU, and battery temperatures to be at most 3 °C above the screen-off baseline and thermal status to be at or below that baseline. It records temperatures, power state, logs, and per-block times. Use `--require-unplugged` with wireless ADB to enforce operation without external power. The timing runner reports wall time. Use the power collector and a valid discharge window for battery energy. [Rebench script](data/valhall-y36m/rebench.py)

```powershell
.venv/Scripts/python.exe benchmarks/data/valhall-y36m/rebench.py build/y36m-rebench
```

The earlier rotated run used the archived binary, USB power, and an eight-second pause. Its results and the recovered missing-launcher failure are preserved with those conditions. [Archived rebench](data/valhall-y36m/rebench-legacy.json)

**Best tested configuration on each device.** Over 96 updates the packed mixed-precision Mali path took a median of **38.261 s**. FP32, the fastest tested CPU configuration in the same campaign, took a median of **45.818 s**. Packed Mali delivered **1.20×** the throughput of that CPU baseline. Both configurations reached a held-out loss of **0.3545** and NDCG@5 of **0.9831** to the reported precision. [Fresh rebench and build fingerprints](data/valhall-y36m/rebench-results.json)

**Mixed precision on both devices.** Mixed-precision CPU took **59.063–63.400 s** across three trials, with a median of **62.688 s**. The throughput ratio computed from the CPU and packed Mali median wall times was **1.64×**. The observed within-round ratios spanned **1.54×–1.66×**. [Per-round measurements](data/valhall-y36m/rebench-results.json)

**FP32 on both devices.** In the separate full-suite run, the CPU took **45.197 s** and Mali took **105.895 s** for the FP32 control. [Full-suite precision controls](data/valhall-y36m/full-rerun-summary.json)

The fresh-build rebench completed all nine trials with the display off and cooldowns of **30.2–160.3 s**. The phone was on USB power, so the run records timing only. An independent build verified the same plugin, worker, and launcher hashes. [Fresh rebench and build fingerprints](data/valhall-y36m/rebench-results.json)

### Host transfer probe

The 4 MiB test ran both protocol packages in ABBA order with three warm-up iterations and 20 checked upload/readback pairs per process. The mean of the two upload medians went from **85.24 to 19.54 ms**, and readback went from **99.42 to 25.65 ms**. A separate socket-level check verified that protocol 7 returned all bytes intact through one shared write request and one shared read request. [Transfer probe](transfer_probe.py) · [Trial timings and binary hashes](data/valhall-y36m/transfer-review.json)

```powershell
$deviceDir = $env:JAX_MALI_PHONE_DIR
if (!$deviceDir) { $deviceDir = '/data/local/tmp/jax-mali-android-arm64' }
adb push benchmarks/transfer_probe.py "$deviceDir/transfer_probe.py"
adb shell -T "$deviceDir/mali-python" "$deviceDir/transfer_probe.py"
```
