# PJRT 错误与复现记录

每个条目记录触发条件、实测结果、修复和验证方法。除非另有说明，
真机是 vivo Y36m（Mali-G57 MC2，Android 13，GPU 驱动 Vulkan 1.1.177）。
完成一个 part 时，把本轮复现的问题和验证结果随代码一起提交。

## Worker 在握手前未校验连接者身份

- Worker 的 abstract Unix socket 接入后直接读取固定握手。能到达 socket 的进程可占用唯一会话，通过握手后也能提交 `MALI_LOAD` 路径。
- Worker 现在在读取握手前用 `SO_PEERCRED` 校验对端的有效 UID。查询失败、凭据大小异常或 UID 不匹配时，关闭该连接并接着监听。
- 在 Y36m 上对接入逻辑注入上述三种失败，验证每条连接都被拒绝，随后同 UID 的连接仍可接入。默认 JAX 训练和 `--abi`、`--async`、`--cache`、`--disconnect` 均通过。[接入代码](worker.c) · [Production 清单](README.md#production-checklist)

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

## LLDB 连上手机 Python 后，PJRT 插件断点仍未解析

- **触发**：通过 glibc loader 启动手机上的 Python，经 Android `lldb-server` 附加，在 `loaded_execute()` 设断点。
- **实测**：JAX 能在 Mali 上实际执行，LLDB 模块列表却没有 `libpjrt_mali.so`，源代码断点不触发。
- **修复**：VS Code 调试任务在初始化 PJRT 前预加载插件并记录手机上的映射基址。CodeLLDB 加载同一次构建的本地符号，并应用该地址。
- **回归**：使用 `Mali phone: PJRT plugin in Python` 启动调试，在 `executable.c` 的 `loaded_execute()` 函数体打源代码断点。

## IREE v3.11.0 的 Vulkan 调用会等待设备侧 fence

- **触发**：在 vivo Y36m 上用 `--iree-execution-model=async-external` 编译两段 StableHLO，传入尚未触发的起始 fence。
- **实测**：保持起始 fence 不触发时，探针超过 30 秒未完成。改用 1 秒看门狗后，第一段调用直到看门狗触发才返回。一次 Release 测量为第一段提交 `1010.454 ms`、第二段 `2.398 ms`、最终等待 `0.003 ms`，最后读回 `[5, 7, 9, 11]`。第一段耗时包含人为设置的等待。
- **原因**：该版本 `queue_alloca` 在主机端等输入 semaphore，而 `queue_execute` 在释放转换后的命令缓冲区之前等完成 semaphore。编译器生成 `coarse-fences` 入口后，Vulkan HAL 仍包含这些等待。[IREE v3.11.0 Vulkan 实现](https://github.com/iree-org/iree/blob/v3.11.0/runtime/src/iree/hal/drivers/vulkan/vulkan_device.cc#L1661)
- **复现**：`run_on_phone.sh --fences` 独立编译并运行探针。退出码 `3` 表示数值正确且提交被看门狗释放。接入 PJRT event 前需先让目标 Vulkan runtime 的 fence 探针返回 `0`。

## 同步执行会卡住 JIT 提交

- **触发**：编译并上传后用 `SIGSTOP` 暂停测试 worker，再提交两次有依赖的执行。
- **原因**：旧 `Execute` 持有 socket 锁等整次执行回包，只有回包后才能构造输出和 ready event。
- **修复**：PJRT 预建输出和 pending event，由后台线程按队列顺序运行。任务持有远端资源引用，完成后通知等待者。回调由独立线程执行，可以等待后续任务。
- **回归**：`--async` 验证暂停期间照常提交、event 未完成和提前删除输入与 executable；恢复后验证输出和回调。`--disconnect` 验证暂停期间 JAX 能串两次编译好的调用，worker 退出后两个结果都报执行错误。

## Worker 退出时，JAX 错误缺少失败操作

- **触发**：在手机上完成 JIT 编译和输入上传后终止本次测试启动的 Mali worker，再执行 JIT。
- **实测**：旧版本只返回 `UNAVAILABLE: Lost connection to Mali worker`，无法从消息判断失败发生在执行还是数据传输。
- **修复**：错误包含当前 worker 操作，并区分发送失败、接收失败、无效回复和连接已关闭。
- **回归**：`run_on_phone.sh --disconnect` 等待 worker 退出，再验证等待执行结果和读取原输入都返回带操作名的 `UNAVAILABLE`。

## JAX 0.6.1 的自动磁盘缓存跳过 Mali 插件

- **触发**：为注册名为 `mali` 的后端配置 `jax_compilation_cache_dir`。
- **原因**：该版本的自动缓存入口只接受 `tpu`、`gpu`、`cpu` 和
  `neuron`。实现 PJRT 序列化回调后，仍需显式保存和加载。
- **处理**：使用 JAX 的 `serialize_executable()` 和
  `deserialize_executable()`。序列化镜像携带 VMFB 校验值和驱动标签。
- **回归**：`run_on_phone.sh --cache` 用两个独立进程验证。第二个进程关闭
  编译入口，拒绝错误头部、损坏的 VMFB 和不匹配的驱动，再用有效镜像跑两次训练。

## G57 上通用 Vulkan 目标产生错误的 FP16 结果

- **触发**：用 IREE v3.11 的通用 Vulkan 目标编译 `x + x`，输入
  `float16[[0.5, 1.25]]`。
- **实测**：独立 Android IREE runner 返回 `[[0.5, 1.375]]`。
  同一份输入用 `--iree-vulkan-target=mali-g57` 编译后返回 `[[1, 2.5]]`。
- **成因**：通用目标的 `iree-convert-to-spirv` 把原来的 FP16 load、add、store
  转成了 FP32，shader 的数组步长变成 4 字节，宿主侧的输入和输出仍是紧密排列的
  FP16。前两个半精度值的字节被当成一个 FP32 相加。输入 `[0.5, 1.25]`
  的 32 位字 `0x3d003800` 加倍后得到 `0x3d803800`，恰好被读回为
  `[0.5, 1.375]`。第二组输入 `[1, 3]` 的手机结果 `[1, 3.25]` 也和该解释一致。
- **修复**：PJRT 编译时为 Mali-G57 显式选择 `mali-g57` 目标。
- **回归**：`run_on_phone.sh` 检查二维和奇数长度的一维 FP16 数组。

## 输出声明会把无符号类型写成 signless 整数

- **触发**：编译返回 `uint32` 的函数，然后检查 VMFB 的
  `iree.abi.declaration`。
- **实测**：底层签名包含 `tensor<...xi32>`，逻辑类型保存在
  `iree.abi.encoding = tensor<...xui32>`。
- **修复**：从 ABI 编码取逻辑 dtype，并校验执行返回的形状和存储表示。
- **回归**：`run_on_phone.sh --abi` 在执行前查询 `uint32[2,3]` 的元数据，
  常规测试验证带最高位的无符号整数实际运算。

## 默认 XLA debug options 的 protobuf map 顺序不稳定

- **触发**：按序比较两次序列化的默认 XLA debug options。
- **实测**：在手机上首次 `jax.jit` 被误报为自定义 debug 选项。不同的是
  字段 357 的 map 条目顺序。
- **修复**：对 protobuf map 比较条目及重复次数，普通字段仍按序比较。
- **回归**：常规 JIT 通过，C ABI 测试仍拒绝自定义 debug 选项。

## 读取优化后 HLO 时触发空 PJRT 回调

- **触发**：首次运行 JAX JIT，JAX 查询 executable 的布局或 HLO 信息。
- **实测**：LLDB 停在由空回调引发的 `SIGSEGV`。发生在编译之后、首次执行之前。
- **修复**：实现 `PJRT_Executable_OptimizedProgram`，对 IREE 后端没有的优化后
  XLA HLO 返回 `UNIMPLEMENTED`，让 JAX 走其回退路径。
- **回归**：JIT 加法、多输出和连续训练均通过。

## Android 文件路径形式的 Unix socket 无法绑定

- **触发**：以 ADB shell 身份在 `/data/local/tmp` 下绑定 socket 文件。
- **实测**：worker 返回 `bind: Permission denied`。
- **修复**：使用 abstract Unix socket。测试为每次运行生成唯一地址。
- **回归**：设备枚举、数组往返及缺失 worker 错误测试均通过。

## Vulkan loader 和物理设备报告的版本不同

- **触发**：根据系统 loader 的 Vulkan 版本判断当前 IREE runtime 能否使用。
- **实测**：loader 是 1.3.0，Mali-G57 物理设备是 1.1.177。较新的 IREE
  Vulkan 后端要求物理设备达到 Vulkan 1.3。
- **处理**：这台手机的编译器和 Android runtime 固定为已验证的 IREE v3.11.0。
- **复现**：运行根目录 README 中的 Vulkan 探针。
