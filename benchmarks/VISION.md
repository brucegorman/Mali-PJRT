# CIFAR-10 training on the vivo Y36m

> **Superseded ratios.** Mali-to-CPU ratios on this page predate Campaign C. Those runs did not pin CPU threads per model, control background processes, or separate the effect of the GPU counter sampler. Use the [Campaign C final table](data/vision-y36m/campaign-c/FINAL_TABLE.md) for current ratios. The measurements here remain as recorded.

## Workloads

Each model trains all of its parameters with momentum SGD (momentum 0.9, learning rate 0.01) and mean cross-entropy. The runner samples a deterministic permutation of the 50,000 training images and uses the same initialization, sample order and step count across devices and precisions at each batch size. It uses a separate fixed subset of the CIFAR-10 test split to report cross-entropy and top-1 accuracy after the selected update budget. The short trials characterize training throughput and numerical agreement over that budget. Dataset loading, image normalization and the augmentation policy are identical across devices. The models use no augmentation.

| Model | Architecture |
|---|---|
| Tiny ViT | 4×4 patches, 64 tokens, width 64, three blocks, four attention heads and MLP expansion 2. |
| MobileNetV2-small | Seven inverted residual blocks with depthwise 3×3 and pointwise convolutions, starting at width 12. |
| ResNet-8 | A regular 3×3 stem and three two-convolution residual blocks at widths 16, 32 and 64. |

These are small CIFAR variants. The CNNs use no batch normalization and lower 1×1 convolutions through matrix multiplication. The fixed IREE version's named convolution conversion rejects the default 2-D stride or dilation in certain cases. On Mali, each regular 3×3 convolution is expressed as two groups that receive the same input and write separate sets of output channels. CPU uses the native ungrouped convolution, and depthwise convolutions keep their original group count on both devices. The split changes the Mali lowering and can add activation traffic. [Model definitions](vision_models.py) · [Compiler issues](../pjrt/BUGS.md#default-convolution-attributes-broke-the-named-2-d-conversion)

## Timing and numerical comparison

- Each batch size runs CPU FP32, CPU mixed, Mali FP32 and Mali mixed in separate processes. Mixed lowers matrix multiplication operands to FP16 with FP32 output and uses FP16 spatial convolution inputs and outputs. Loss, residual and normalization arithmetic and the parameter and momentum state are FP32. The trial warms up one update from the initial state, discards the warm-up update and synchronizes after every timed update. The initial state and all timed input batches are placed before timing. The timed interval includes submission, execution and synchronization on the phone. Loss readback, compilation and validation run outside that interval.
- Persistent JAX compilation caching is disabled. `trace_and_lower_s` covers `jax.jit(...).lower(...)`. `compile_and_load_s` covers `.compile()` on the phone, including executable loading. Training and validation compilation are measured separately. On Mali, this includes running the bundled IREE compiler and loading the Vulkan executable in the worker. On CPU, compilation uses the phone's JAX/XLA CPU backend.
- The comparison gates each candidate against the CPU FP32 loss trajectory and final weights at that batch size. It also checks the CPU trajectory and weights at matching precision. The fixed loss tolerance is `0.01 + 0.003 × abs(reference_loss)` for each update. The relative L2 tolerance for final parameters is `0.01`. Accuracy and held-out loss are reported separately. The headline divides the median training times of the fastest tested, numerically eligible CPU and Mali configurations. Both same-precision ratios are recorded with the same timing convention.
- The runner records live Android HAL temperatures before and after each trial. It waits for the configured minimum cool-down and a start condition of CPU and GPU at or below the configured threshold with thermal status 0. It changes the ordering across batches and rounds. The battery and power attachment state are recorded separately for the timing campaign.

## Memory accounting on unified memory

`device_bytes_peak` and `host_bytes_peak` are fields from the IREE Vulkan HAL allocator accounting from worker creation through disposal of the trial's client. The pinned native Vulkan release path frees buffers without decrementing those statistics. In the original runs `device_bytes_peak` can therefore accumulate bytes from already-released buffers and cannot represent live peak memory. A separate diagnostic worker later fixed native release accounting and cross-checked Tiny ViT `mixed` (24 updates) against an independent `VkMemoryRequirements.size` ledger, `/proc/<pid>/smaps` (`/dev/mali` `Size`), and `dumpsys meminfo` `Graphics`. Across batches 16, 32, and 64 the corrected HAL/Vulkan peak is **40.66**, **57.89**, and **94.94 MiB** (matching `/proc` `smaps` at 43.96–98.52 MiB and `dumpsys Graphics` at 44.22–98.90 MiB within 3.30–3.96 MiB of driver overhead), fitting `22.13 MiB + 1,161.98 KiB/image` (`R² = 0.9997`). Compared with the 799.5 KiB/image saved-activation estimate, the +362.48 KiB/image slope gap comes from the compiler's `stream.resource.alloca <transient>` peak workspace and alignment (`1,089.89 KiB/image`, +290.39 KiB/image) plus 24 preloaded input batches (`72.09 KiB/image`), while `19.43 MiB` of the fixed intercept comes from `trajectory.append(loss)` retaining all 24 step output buffers (`848,960 B` each) until `jax.device_get`. [Allocator accounting bug](../pjrt/BUGS.md#vulkan-allocator-statistics-missed-native-buffer-frees) · [Tiny ViT memory report](data/vision-y36m/vit-sweep/memory/README.md)

The trial also records `VmHWM` and `VmRSS` from `/proc/<pid>/status` for the Python process and for the GPU worker. `VmHWM` is the process's lifetime peak resident set through the sample. `VmRSS` is the resident set at the sample. Training and validation end samples are recorded separately. The Python process's values exclude the separate IREE compiler process. GPU allocations can be missing from RSS or shared with another process, so the worker's RSS, Python's RSS and allocator counters should be read independently.

The three-step MLP probe reported IREE accounting values of **136.82 MiB** for device and **4.38 MiB** for host allocations. Released native buffers can remain in those totals. The worker's `/proc` RSS peak was **92.99 MiB**. `dumpsys meminfo` reported **9.10 MiB** of worker `Graphics` at the final sample. Its graphics entry is a driver-attributed snapshot. [MLP probe source](vision_memory_probe.py) · [Raw measurements](data/vision-y36m/memory-pilot.json) · [Allocator accounting bug](../pjrt/BUGS.md#vulkan-allocator-statistics-missed-native-buffer-frees)

## First sweep results

The Y36m completed all 36 configurations with batch sizes 2, 8 and 16, one measured trial per configuration, 24 optimizer updates and 128 fixed test images. The run order was ResNet-8, Tiny ViT, then MobileNetV2-small. Each trial waited at least 20 seconds and required thermal status 0 and a start temperature of at most 38 °C. Recorded start temperatures on the CPU and GPU sensors were 27.4–35.7 °C. The phone was USB-powered. The results give a first measurement of each configuration. [Manifest](data/vision-y36m/sweep-manifest.json) · [Trial records](data/vision-y36m/sweep-results.json) · [Power attachment](data/vision-y36m/battery.txt)

The two throughput columns show each device's fastest eligible configuration in images/s. The last three columns give the ratio of Mali throughput to CPU throughput. MobileNetV2-small uses the split-convolution fallback in its stem. The ResNet-8 measurements appear in the [compiler fallback analysis](#resnet-8-compiler-fallback).

| Model | Batch | Best CPU | Best Mali | Best / best | Both FP32 | Both mixed |
|---|---:|---:|---:|---:|---:|---:|
| Tiny ViT | 2 | 51.77 (FP32) | 65.15 (FP32) | 1.26 | 1.26 | 1.5 |
| Tiny ViT | 8 | 61.97 (FP32) | 157.73 (FP32) | 2.55 | 2.55 | 2.57 |
| Tiny ViT | 16 | 81.38 (mixed) | 265.54 (mixed) | 3.26 | 3.38 | 3.26 |
| MobileNetV2-small | 2 | 79.11 (FP32) | 47.76 (FP32) | 0.604 | 0.604 | 0.552 |
| MobileNetV2-small | 8 | 137.87 (FP32) | 136.66 (FP32) | 0.991 | 0.991 | 0.943 |
| MobileNetV2-small | 16 | 148.54 (mixed) | 120.18 (FP32) | 0.809 | 0.811 | 0.753 |

Tiny ViT's fastest CPU configuration at batch 16 was mixed at 4.718 s compared with 5.239 s in FP32. The fastest Mali configuration was mixed at 1.446 s. The best-to-best ratio was 3.26.

Across the measured shapes, on-device training compile and load ranged from 0.93 to 3.58 s on CPU and 14.02 to 31.55 s on Mali. The Mali IREE device counter ranged from 97.9 to 647.8 MiB and includes allocations that may already have been released. At training end the Mali worker's process RSS high-water mark ranged from 56.7 to 88.0 MiB. The CPU Python process's corresponding range was 200.2 to 272.3 MiB. [Trial records](data/vision-y36m/sweep-results.json) · [Allocator accounting bug](../pjrt/BUGS.md#vulkan-allocator-statistics-missed-native-buffer-frees)

All loss and parameter checks passed. The largest per-update loss error against the CPU FP32 reference was 0.007753. The maximum against the CPU at matching precision was 3.695e-05 for Mali FP32 and 0.003213 for Mali mixed. The largest relative L2 error in final parameters against CPU FP32 was 0.0007274. The table gives the held-out top-1 count and mean cross-entropy after 24 updates for the fastest eligible configurations.

| Model | Batch | CPU top-1 | Mali top-1 | CPU validation loss | Mali validation loss |
|---|---:|---:|---:|---:|---:|
| Tiny ViT | 2 | 18/128 | 18/128 | 2.3851 | 2.3851 |
| Tiny ViT | 8 | 27/128 | 27/128 | 2.0964 | 2.0964 |
| Tiny ViT | 16 | 33/128 | 33/128 | 2.0725 | 2.0725 |
| MobileNetV2-small | 2 | 13/128 | 13/128 | 2.3016 | 2.3016 |
| MobileNetV2-small | 8 | 9/128 | 9/128 | 2.3024 | 2.3024 |
| MobileNetV2-small | 16 | 10/128 | 10/128 | 2.3027 | 2.3027 |
| ResNet-8 | 2 | 13/128 | 13/128 | 2.3068 | 2.3068 |
| ResNet-8 | 8 | 22/128 | 22/128 | 2.2840 | 2.2840 |
| ResNet-8 | 16 | 19/128 | 19/128 | 2.2889 | 2.2889 |

![CIFAR-10 cross-entropy at every timed update for all four configurations](figures/vision-loss.png)

### Batch 128 Tiny ViT check

With live memory verified far below Android's ~3 GiB `MemAvailable`, Tiny ViT also fits at batch 128 (**169.45 MiB** mixed, **206.41 MiB** FP32 on 24 updates in the corrected HAL/Vulkan ledger) and passes all 24-update numerical checks. Under the 3-repeat rotating protocol (`steps=55`, timing windows 15.68–47.84 s, fixed `cpu-fp32` batch-8 control median **63.30 images/s**), only the fastest CPU precision from the 24-step probe (`CPU mixed`, 151.13 vs `CPU FP32` 148.69 images/s) was timed on CPU: median throughputs are **447.75 images/s** for Mali mixed, **370.88 images/s** for Mali FP32, and **151.66 images/s** for CPU mixed (**2.95×** Mali/CPU). [Batch 128 measurements](data/vision-y36m/vit-sweep/memory/batch128.json) · [Memory report](data/vision-y36m/vit-sweep/memory/README.md)

## ResNet-8 compiler fallback

The original sweep ran ResNet-8 on Mali with the split-convolution workaround at every 3×3 layer. Its throughput fell from 5.88 to 4.59 images/s as batch grew from 2 to 16.

| Batch | CPU native convolution, images/s | Mali split convolution, images/s |
|---|---:|---:|
| 2 | 86.53 | 5.88 |
| 8 | 163.38 | 5.15 |
| 16 | 193.86 | 4.59 |

The ResNet-8 Mali results from the first sweep use split convolution. At batch 16, FP32 training went from **4.59 images/s** with split convolution to **44.47** with an explicit ungrouped import, **62.30** with im2col, and **137.22** with im2col-pad4. The first two figures come from 24-update measurements. The im2col figures are medians of three rotating trials with timing windows of at least 10 seconds. Pad4 reached **0.719×** the native-convolution CPU baseline in the same campaign. [ResNet investigation](data/vision-y36m/resnet-investigation/README.md)

### Convolution path isolation

On the same Y36m, the probe measures one FP32 ResNet-8 layer with NHWC input `batch × 32 × 32 × 16` and a `3 × 3 × 16 × 16` filter, stride 1 and SAME padding. The split case uses the benchmark's JAX rewrite. The ungrouped case enters at `linalg.conv_2d_nhwc_hwcf` with explicit two-element attributes, bypassing the broken StableHLO conversion. Both use the pinned on-phone IREE compiler and its `mali-g57` Vulkan target. Each case uses the same weights and image values and agrees with the native CPU output within `2.39e-6` maximum absolute error. Each row reports wall time per call from two runs of 12 iterations in split, ungrouped, ungrouped, split order. [Probe source](conv_path_probe.py) · [Raw data and tool fingerprints](data/vision-y36m/resnet-conv-probe.json)

| Batch | Split, ms | Ungrouped, ms | Split / ungrouped | Split / ungrouped with prepared inputs |
|---|---:|---:|---:|---:|
| 2 | 38.75 | 4.43 | 8.74× | 9.23× |
| 8 | 131.90 | 11.21 | 11.77× | 10.66× |
| 16 | 252.55 | 16.25 | 15.54× | 17.41× |

At batch 16 the Flow IR shows two extra copy dispatches in the split graph to construct the duplicated input. The split contraction also has an explicit group iteration and loads a `16 × 34 × 34 × 2 × 16` activation tensor, with eight output channels per group. The ungrouped contraction reads a `16 × 34 × 34 × 16` activation tensor and produces all 16 output channels. With padding and duplication prepared outside the timed graph, both modules execute a single convolution dispatch. In that comparison the split path takes **252.33 ms** and the ungrouped path takes **14.50 ms** at batch 16. The persistent gap isolates the grouped contraction path and its input representation from the copy dispatches. Separate profiling identifies structural-zero work in dX and long reductions in dW. [Full training dispatch profile](data/vision-y36m/resnet-investigation/dispatch16.md)

## Reproduce on Android

Install the offline Android bundle built from this revision and download the official Python CIFAR-10 archive. The runner verifies its SHA-256 and stages it through ADB. A phone-side preparation step makes memory-mappable arrays from the archive. Every measured compilation and update runs on the phone. [Offline bundle](../README.md#install-the-offline-android-bundle) · [CIFAR-10 download](https://www.cs.toronto.edu/~kriz/cifar.html)

```powershell
$trialDir = (adb shell -T mktemp -d /data/local/tmp/jax-mali-vision.XXXXXX).Trim()
python benchmarks/run_vision_y36m.py --phone-dir $env:JAX_MALI_PHONE_DIR --remote-dir $trialDir `
    --archive build/cifar-10-python.tar.gz --output build/vision-cifar10 `
    --batches 2 8 16 --steps 24 --eval-examples 128 --repeats 3
python benchmarks/plot_vision.py build/vision-cifar10/summary.json build/vision-cifar10/loss.png
```

To resume, use the same study settings and output directory. Omit `--archive` if the data is already prepared in the remote directory. Successful trials are reused when their result and parameter checkpoint are present and the runtime, source and study settings match the manifest. Increasing `--repeats` adds rounds. The output contains per-trial logs, parameters, thermal readings and loss trajectories. The official dataset and temporary weight files stay out of the repository.

The independent memory probe uses the same installed bundle.

```powershell
adb push benchmarks/vision_memory_probe.py "$trialDir/vision_memory_probe.py"
adb shell -T "MALI_ALLOCATOR_STATS=1 sh '$env:JAX_MALI_PHONE_DIR/pjrt/run_on_phone.sh' --python '$trialDir/vision_memory_probe.py'"
```

For the convolution probe, build `iree-run-module` and `iree-benchmark-module` from the pinned IREE Android build, stage them and `conv_path_probe.py`, and make the two binaries executable on the phone. Invoke the script with `run_on_phone.sh --script`. Pass `--runner`, `--benchmark` and `--output` with absolute device paths. Repeat with `--prepad` and a separate output directory for the single-dispatch comparison.
