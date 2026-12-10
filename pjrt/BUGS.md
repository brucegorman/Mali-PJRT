# PJRT bug and reproduction log

The default test device is the vivo Y36m with Mali-G57 MC2, Android 13, and Vulkan 1.1.177. Record the trigger, observed behavior, and verification for each issue alongside the relevant changes.

## Vulkan allocator statistics missed native buffer frees

- Repeated native Vulkan allocations in the pinned IREE build increase `device_bytes_peak` even when prior buffers have been freed. At fixed batch 16 FP32, 24 updates gave 647.82 MiB and 225 updates gave 5,625.83 MiB in the old counter. The approximately 24.77 MiB per extra update follows from subtracting the one-update counter and dividing by the update difference. The compiler schedules a similarly sized transient arena once per training step. [Original update-budget measurements](../benchmarks/data/vision-y36m/vit-sweep/memory-steps.json) · [Transient allocation records](../benchmarks/data/vision-y36m/vit-sweep/allocation-plan.json)
- `iree_hal_buffer_recycle` enters allocator deallocation only when `pooling_allocator` is set. An ordinary native buffer uses its release callback, which calls `vkFreeMemory` without calling `iree_hal_allocator_statistics_record_free`. The allocator's high-water mark subtracts recorded frees, so missing records make the counter accumulate released allocations. [Pinned-source audit](../benchmarks/data/vision-y36m/vit-sweep/ALLOCATOR.md)
- Reports label the original counter as accounting data. A separate diagnostic worker ([build_memory_diagnostic.py](../benchmarks/data/vision-y36m/vit-sweep/memory/build_memory_diagnostic.py)) now calls `iree_hal_allocator_statistics_record_free` inside the native buffer release callback alongside an independent `VkMemoryRequirements.size` ledger. Across 24-step Tiny ViT `mixed` runs at batches 16, 32, 64, and 128, the corrected HAL peak matches the independent Vulkan ledger byte-for-byte (**40.66**, **57.89**, **94.94**, and **169.45 MiB**), returns `live_bytes == 0` with `alloc_count == free_count` at exit, and cross-checks against `/proc/<pid>/smaps` `/dev/mali` `Size` (**43.96–172.96 MiB**) and `dumpsys meminfo` `Graphics` (**44.22–173.49 MiB**). [Tiny ViT memory report](../benchmarks/data/vision-y36m/vit-sweep/memory/README.md)

## Training loop retained every step's output buffers

- Trigger: `vision_trial.py` (and `memory_trial.py`) appends each step's scalar loss (`trajectory.append(loss)`) during the training loop and converts `trajectory` via `jax.device_get((state[0], trajectory))` only after training finishes.
- Observed behavior: In the 24-step Tiny ViT `mixed` diagnostic runs, 24 live `848,960 B` step output buffers stayed resident simultaneously until training end, adding **19.431 MiB** (`20,375,040 B`) to the live device memory peak across batches 16, 32, 64, and 128.
- Cause: `train()` packs `(params, momentum, loss)` into a single `!stream.resource<external>` output buffer (`424,448 + 424,448 + 4` bytes padded to `848,960 B`), so keeping a Python reference to each step's `loss` view retains the full output buffer until `jax.device_get`.
- Status: Unfixed (the training loop was left unmodified; reported measured peaks in `memory/README.md` include these retained output buffers).
- Regression: Confirmed by per-allocation `MALI_VK_ALLOC` / `MALI_VK_FREE` live-buffer snapshots at peak across batches 16–128. [24-step peak breakdown](../benchmarks/data/vision-y36m/vit-sweep/memory/summary.json) · [Tiny ViT memory report](../benchmarks/data/vision-y36m/vit-sweep/memory/README.md)

## The bundled IREE linker could not start on Android

- The vision training graph contains constant expressions that IREE evaluates at compile time using its embedded LLVM CPU backend. `iree-compile` invoked `iree-lld` and failed with `No such file or directory` even though the binary was present. The ELF interpreter named by the wheel is absent on Android.
- The phone launcher sets `IREE_LLVM_EMBEDDED_LINKER_PATH` to a packaged launcher for the wheel's linker. It invokes the linker through the same bundled glibc interpreter as `iree-compile`. The Tiny ViT and MobileNetV2-small graphs compiled and ran on the Y36m after the change. [Linker launcher](iree-lld.sh)

## Default convolution attributes broke the named 2-D conversion

- A standard NHWC 3×3 convolution failed before Vulkan code generation. JAX emitted unit stride and dilation pairs. The pinned StableHLO canonicalizer removes default pairs, and the named convolution conversion constructs a length-one dense attribute when either pair is absent. `linalg.conv_2d_nhwc_hwcf` requires length two. NCHW input also reached the broken conversion.
- The vision benchmark uses an equivalent two-group convolution for Mali's ordinary spatial convolutions. Each group receives the original full input and produces a disjoint half of the output channels. The additional input concatenation and changed lowering can affect performance. Separate forward and gradient probes passed against on-phone CPU for both stride 1 and stride 2. [Pinned StableHLO conversion](https://github.com/openxla/stablehlo/blob/46af9d3590bc712d1c9e2f8ef408d2ecbb6108a3/stablehlo/conversions/linalg/transforms/StablehloToLinalgConvolution.cpp#L251-L282) · [Benchmark implementation](../benchmarks/vision_models.py)
- A matched FP32 forward probe bypassed the conversion by entering at the named ungrouped Linalg operation. At batch 16 the grouped implementation remained 17.41× slower with both input preparations moved outside the timed graph. [Convolution path isolation](../benchmarks/VISION.md#convolution-path-isolation)
- The complete batch-16 FP32 training graph ran at 4.59 images/s with split convolution versus 44.47 images/s with explicit ungrouped import, a roughly 10× throughput loss. The explicit import uses a temporary compiler shim for diagnosis. [Ungrouped training report](../benchmarks/data/vision-y36m/resnet-investigation/REPORT.md)

## Unaligned stem width selected the scalar Vulkan matmul pipeline

- The FP32 im2col stem has a patch width of `3 × 3 × 3 = 27`, which is not divisible by four. The width is K in the forward matmul and N in the dW matmul. At batch 16 the dW shape is `16 × 27 × 16384` in M, N, K order.
- The pinned IREE compiler selected `SPIRVBaseDistribute` for this unaligned dW shape, with no K-reduction tile. The original shape took 145.64 ms in the full training graph. Padding the stem to four input channels widened the dW output to 36, selected `SPIRVBaseVectorize` with a K tile of four, and reduced the corresponding dispatch to 4.88 ms. [Original codegen](../benchmarks/data/vision-y36m/resnet-investigation/dispatch16-im2col-codegen.json) · [Padded codegen](../benchmarks/data/vision-y36m/resnet-investigation/pad4/codegen.json)
- The benchmark appends a zero image channel after normalization and initializes its stem weights to zero. The isolated stem probe reproduced the speedup, from 123.80 to 4.44 ms. At batches 2, 8 and 16, the 24-update padded and unpadded Mali runs agreed within the original loss and weight tolerances. [Stem probe and numerical regression checks](../benchmarks/data/vision-y36m/resnet-investigation/pad4/PAD4.md)

## Strided residual projection produced an invalid scatter during differentiation

- `x[:, ::2, ::2, :]` in the ResNet-8 projection lowered through a gather. Its adjoint reached `iree_linalg_ext.scatter` and was rejected because of the dimension map.
- The benchmark expresses regular decimation as a `jax.lax.slice` with explicit strides. It preserves the selected positions and gives differentiation a slice with a padding adjoint. [Projection implementation](../benchmarks/vision_models.py)

## FP32 convolution outputs caused an operand type mismatch during JAX differentiation

- With FP16 input and filter tensors and `preferred_element_type=jnp.float32`, JAX 0.6.1's convolution transpose attempted a convolution with one FP16 operand and one FP32 operand.
- The mixed vision cases use a convolution result of the same type as its two operands, then convert it to FP32 for the next arithmetic. Stride 1 and stride 2 gradient probes passed with that path. The matrix multiplications still request FP32 output. [Convolution implementation](../benchmarks/vision_models.py)

## Worker accepted connections before checking the peer UID

- A process that could reach the abstract socket could occupy the worker's sole session and submit `MALI_LOAD` after the handshake.
- The worker now checks the effective UID via `SO_PEERCRED` before reading the handshake. It closes rejected connections and continues accepting clients.
- Injected lookup failure, malformed credential length, and UID mismatch all failed. A subsequent same-UID client passed JAX training, `--abi`, `--async`, `--cache`, and `--disconnect`. [Worker](worker.c)

## Training package omitted its worker launcher dependency

- A manual rebench replaced the package's `smoke.py` with the ranker and missed the `pjrt_smoke.py` alias. The first packed run failed before JAX initialization with `ModuleNotFoundError`.
- The old run finished after staging the dependency. The current runner stages the ranker as `valhall_ranker.py`, starts it explicitly, and imports the worker lifecycle from `phone_python.py`. The rebench builds a complete package and checks the hashes after staging. [Benchmark runner](../benchmarks/run_y36m.py) · [Rebench](../benchmarks/data/valhall-y36m/rebench.py)

## Display state format varied on Vivo Android

- The first clean-build rebench stopped before its first trial. `dumpsys power` printed a service object under `Display Power` on this firmware.
- The rebench now reads the internal physical display state from `dumpsys display`. It checks that state before and after each measured trial. [Rebench](../benchmarks/data/valhall-y36m/rebench.py)

## Sustained Mali training needed a worker timeout override

- The DNN fixture starts 96 training steps through `run_worker()` in `smoke.py`.
- After 11 probes and the CPU run passed, the first Mali launch failed because the worker helper did not accept the `timeout` keyword. It failed before submitting GPU work.
- The helper accepts a timeout override and defaults to 90 seconds. The disconnect test keeps its 30-second limit. The benchmark runner records each process's exit status.
- The rerun reused the completed probes and CPU control and finished all three Mali training runs. [Benchmark runner](../benchmarks/run_y36m.py)

## The restored ranker fixture lacked a `median` import

- The first on-device CPU process finished training and raised `NameError` while printing the median.
- Restoring `statistics.median` allowed all eight small-model and batch-sweep processes to finish. [Benchmark fixture](../benchmarks/valhall_ranker.py)

## The SPIR-V compiler accepted the tuning flag and kept the default tiles

- IREE v3.11.0 accepted `--iree-codegen-tuning-spec-path` while compiling mixed-precision GEMMs for `mali-g57`.
- The executable configuration showed the default `8 × 2` workgroup for the `balanced` candidate, which requested `8 × 4`.
- Switching to `--iree-codegen-transform-dialect-library` matched the forward and both gradient contractions. It also selected `SPIRVMatmulPromoteVectorize` for `shared`.
- Inspect the generated executable configurations to verify the selected tiles. On the phone, `MALI_IREE_TUNING_SPEC` passes the same compiler flag. [Valhall benchmark](../benchmarks/README.md#valhall-gemm-and-activation-storage)

## Y36m battery traces include external-power status

- A Perfetto capability probe collected 29 battery samples during USB power and exposed no hardware rails. Perfetto v25 also rejected `BATTERY_COUNTER_VOLTAGE`, and streaming the binary trace through the ADB shell changed line endings.
- The collector writes a device trace file, transfers it with `adb pull`, and separately samples battery voltage and power status. Battery energy comparisons require a discharge window. External meters and available hardware rails can be compared in separate campaigns. [Benchmark instructions](../benchmarks/README.md)

## Y36m VINSTR dumps contain an empty memory counter block

- Streamline and HWCPipe both reported zero L2 lookups and aggregate external bus beats during GEMM. Shader-side external reads were nonzero. [Streamline measurements](../benchmarks/data/valhall-y36m/streamline-gemm.json)
- A direct reader requested VINSTR dumps through kbase 11.38 and inspected each slot in the kernel's 1,536-byte mapping. With only the memory counters requested, slot 2 alone reported an enable mask of `0xffff`. Every payload counter in that slot was zero during a Vulkan vector add with two 64 MiB inputs. The same slot stayed empty when all blocks were requested, while the two shader blocks reported activity. Both runs passed the GPU result check.
- Calling `GET_API_VERSION` before the dump also reproduced the zeroes. Vivo's public Android 13 MT6833 source patches the returned header from the client's enable map, so the returned mask confirms the request reached VINSTR. The running phone uses a newer kernel, and the ADB shell could not read its `mali_kbase_mt6833.ko` module. The register programming and hardware dump stages still need separate evidence. [Vivo Open Source](https://opensource.vivo.com/)
- `kinstr_prfcnt` returned `ENOTTY`. A separate Perfetto trace captured CPU scheduling and frequency events and reported the MediaTek `perf_tracker/perf_index_gpu` and `perf_tracker/perf_index_s` events as unknown. Mark the L2 hit rate and aggregate bus bandwidth as unavailable on this device.

## LLDB did not resolve phone Python plugin breakpoints

- After attaching to glibc Python through Android `lldb-server`, `libpjrt_mali.so` was missing from LLDB's image list and `client_create()` breakpoints did not fire.
- The VS Code debug task preloads the matching plugin, reports its mapping base, and applies that slide to local symbols in CodeLLDB. Set a breakpoint in `loaded_execute()` in the phone Python configuration and continue from the first stop. [Debug setup](README.md#debug-with-vs-code)

## IREE v3.11.0 can wait for the Vulkan start fence during submission

- A StableHLO chain compiled with `--iree-execution-model=async-external` stalled while its input fence was unsignaled. With a one-second watchdog, a release build spent `1010.454 ms` in the first submission, `2.398 ms` in the second, and `0.043 ms` in the final wait. The result was `[5, 7, 9, 11]`.
- The runtime waits on a host semaphore in `queue_alloca` and on completion in `queue_execute` before releasing converted command buffers. The compiler emits `coarse-fences` entry points while those HAL waits remain active.
- `run_on_phone.sh --fences` compiles the chain independently. Exit `3` records correct output after the watchdog opens the gate. Exit `0` records submission before the gate signals. [IREE source](https://github.com/iree-org/iree/blob/v3.11.0/runtime/src/iree/hal/drivers/vulkan/vulkan_device.cc#L1661) · [Fence probe](README.md#probe-vulkan-fence-submission)

## Synchronous execute stalled JIT submission

- After compiling and uploading, a test paused the worker with `SIGSTOP` and submitted two dependent calls. The original execute path held the socket lock through the reply and delayed creation of outputs and the ready event.
- PJRT now creates pending outputs and an event before queuing the call. A dispatcher retains resources through completion, and a callback thread runs callbacks independently.
- `--async` tests submission while paused, pending events, early deletion, and successful completion. `--disconnect` tests that both dependent results report an execution error when the worker exits. [Dispatch](async.c) · [C ABI test](abi_smoke.c)

## Worker exit originally hid the failed operation

- Stopping the worker after JIT compilation and upload produced `UNAVAILABLE: Lost connection to Mali worker` for distinct failed operations.
- Worker errors now identify the operation and distinguish failed sends, failed receives, invalid replies, and closed connections. `--disconnect` checks errors from both queued executions and readback. [Error mapping](buffer.c)

## JAX 0.6.1 skips the automatic disk cache for Mali

- The automatic entry point accepts `tpu`, `gpu`, `cpu`, and `neuron`. Use `serialize_executable()` and `deserialize_executable()` on Mali. The image carries a VMFB checksum and Vulkan driver identity.
- `--cache` runs two processes. The second disables compilation, rejects invalid headers, modified VMFB payloads, and mismatched drivers, then runs the valid image twice. [Cache example](README.md#reuse-a-compiled-executable-after-restart)

## The generic Vulkan target produced incorrect FP16 results on G57

- For `x + x` with `float16[[0.5, 1.25]]`, the generic standalone IREE runner returned `[[0.5, 1.375]]`. The `mali-g57` target returned `[[1, 2.5]]`.
- The generic SPIR-V conversion widened the loads, additions, and stores to FP32 with four-byte strides while the host tensors used packed FP16. The word `0x3d003800` was doubled as FP32 to `0x3d803800`, which interpreted as two FP16 values explains the result. The second input `[1, 3]` also returned the predicted `[1, 3.25]`.
- The compiler selects `mali-g57` on G57. The default device test includes two-dimensional and odd-length FP16 arrays. [Compiler selection](executable.c) · [Device smoke](smoke.py)

## IREE used signless storage types for unsigned outputs

- The reflected function signature used `tensor<...xi32>`. The logical type appeared as `tensor<...xui32>` in `iree.abi.encoding`.
- Metadata parsing now reads the logical type and validates output shape and storage representation. The ABI test checks `uint32[2,3]` before execution and the device test includes a high-bit unsigned operand. [Metadata parser](output_metadata.c)

## XLA debug options serialized protobuf maps in different orders

- An ordered comparison of two serialized defaults rejected the first `jax.jit` on the phone. Map field 357 had a different order.
- The comparison checks map entries and multiplicities and retains ordered comparison for ordinary fields. JIT passes and the ABI test rejects custom debug options. [Compile options](compile_options.c)

## Querying optimized HLO reached an empty PJRT callback

- The first JIT stopped at a null callback with `SIGSEGV` after compilation and before execution, while JAX queried layouts or HLO.
- `PJRT_Executable_OptimizedProgram` returns `UNIMPLEMENTED` for the unavailable optimized XLA HLO, so JAX uses its fallback. JIT addition, multiple outputs, and chained training pass. [Executable callbacks](executable.c)

## Android rejected a filesystem Unix socket

- ADB shell `bind()` on a socket path under `/data/local/tmp` returned `Permission denied`.
- The worker uses the abstract Unix namespace. Each test creates a unique address. Device enumeration, transfer round trips, and the missing worker test pass. [Protocol](protocol.h)

## Vulkan loader and physical device reported different versions

- The Y36m loader reports 1.3.0 and its Mali-G57 physical device reports 1.1.177. IREE v3.14.0 needs a Vulkan 1.3 physical device for this path.
- The phone compiler and runtime use IREE v3.11.0. Use the standalone probe to inspect the loader and physical device independently. [Vulkan probe](../bringup/README.md#device-probe)
