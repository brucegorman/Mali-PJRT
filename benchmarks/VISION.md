# CIFAR-10 training on the vivo Y36m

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

`device_bytes_peak` and `host_bytes_peak` are the separate byte high-water marks reported by the IREE Vulkan HAL allocator from worker creation through disposal of the trial's client. This includes the preparation, warm-up, resident inputs, training and validation allocations seen by that allocator. Each category can peak at a different time. The counters describe the allocator's accounting and exclude allocations outside it. CPU trials have no Vulkan allocator counter.

The trial also records `VmHWM` and `VmRSS` from `/proc/<pid>/status` for the Python process and for the GPU worker. `VmHWM` is the process's lifetime peak resident set through the sample. `VmRSS` is the resident set at the sample. Training and validation end samples are recorded separately. The Python process's values exclude the separate IREE compiler process. GPU allocations can be missing from RSS or shared with another process, so the worker's RSS, Python's RSS and allocator counters should be read independently.

The three-step MLP probe reported IREE device and host allocation peaks of **136.82 MiB** and **4.38 MiB**. The worker's `/proc` RSS peak was **92.99 MiB**. `dumpsys meminfo` reported **9.10 MiB** of worker `Graphics` at the final sample. Its graphics entry is a driver-attributed snapshot. The three measurements account for different things and have different timing scopes. [MLP probe source](vision_memory_probe.py) · [Raw measurements](data/vision-y36m/memory-pilot.json)

## First sweep results

The Y36m completed all 36 configurations with batch sizes 2, 8 and 16, one measured trial per configuration, 24 optimizer updates and 128 fixed test images. The run order was ResNet-8, Tiny ViT, then MobileNetV2-small. Each trial waited at least 20 seconds and required thermal status 0 and a start temperature of at most 38 °C. Recorded start temperatures on the CPU and GPU sensors were 27.4–35.7 °C. The phone was USB-powered. The results give a first measurement of each configuration. [Manifest](data/vision-y36m/sweep-manifest.json) · [Trial records](data/vision-y36m/sweep-results.json) · [Power attachment](data/vision-y36m/battery.txt)

The two throughput columns show each device's fastest eligible configuration in images/s. The last three columns give the ratio of Mali throughput to CPU throughput.

| Model | Batch | Best CPU | Best Mali | Best / best | Both FP32 | Both mixed |
|---|---:|---:|---:|---:|---:|---:|
| Tiny ViT | 2 | 51.77 (FP32) | 65.15 (FP32) | 1.26 | 1.26 | 1.5 |
| Tiny ViT | 8 | 61.97 (FP32) | 157.73 (FP32) | 2.55 | 2.55 | 2.57 |
| Tiny ViT | 16 | 81.38 (mixed) | 265.54 (mixed) | 3.26 | 3.38 | 3.26 |
| MobileNetV2-small | 2 | 79.11 (FP32) | 47.76 (FP32) | 0.604 | 0.604 | 0.552 |
| MobileNetV2-small | 8 | 137.87 (FP32) | 136.66 (FP32) | 0.991 | 0.991 | 0.943 |
| MobileNetV2-small | 16 | 148.54 (mixed) | 120.18 (FP32) | 0.809 | 0.811 | 0.753 |
| ResNet-8 | 2 | 86.53 (FP32) | 5.88 (FP32) | 0.068 | 0.068 | 0.0752 |
| ResNet-8 | 8 | 163.38 (FP32) | 5.15 (FP32) | 0.0315 | 0.0315 | 0.0322 |
| ResNet-8 | 16 | 193.86 (FP32) | 4.59 (FP32) | 0.0237 | 0.0237 | 0.0255 |

Tiny ViT's fastest CPU configuration at batch 16 was mixed at 4.718 s compared with 5.239 s in FP32. The fastest Mali configuration was mixed at 1.446 s. The best-to-best ratio was 3.26. The timings for the two CNNs include the Mali split-convolution path.

Across the measured shapes, on-device training compile and load ranged from 0.93 to 3.58 s on CPU and 14.02 to 31.55 s on Mali. The Mali IREE device allocation high-water mark ranged from 97.9 to 647.8 MiB. At training end the Mali worker's process RSS high-water mark ranged from 56.7 to 88.0 MiB. The CPU Python process's corresponding range was 200.2 to 272.3 MiB. Compile, evaluation and raw memory values for each run are in the [trial records](data/vision-y36m/sweep-results.json).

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
