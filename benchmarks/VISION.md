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
