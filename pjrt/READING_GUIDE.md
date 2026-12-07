# JAX Mali PJRT source guide

Start with `dispatch()` in `abi_smoke.c`, then follow `loaded_execute()` in `executable.c`, `execute()` in `async.c`, and `execute_module()` in `worker_buffers.c`. This follows a call from the C API to the Android GPU worker. Read compilation, caching, and debugging after you can trace that call. [C ABI smoke test](abi_smoke.c)

## Processes and interfaces

```text
Android phone
  Linux arm64 with glibc                   Android arm64 with Bionic
  Python → JAX → libpjrt_mali.so           mali_worker → IREE runtime → Vulkan → Mali
                       │                         │
                       └── abstract Unix socket ┘
                       │
                       └── iree-compile child process: StableHLO → VMFB
```

The host builds the Linux plugin and the native Android worker. The phone compiles models. The compiler accepts StableHLO and produces VMFB bytecode. The worker loads that bytecode and executes it. Remote input, output, and executable handles belong to the current socket connection.

| Interface | Responsibility | Source |
|---|---|---|
| PJRT C API | JAX calls the function table exported by `GetPjrtApi()`. Each callback accepts a `PJRT_*_Args` structure. | [plugin.c](plugin.c) |
| Socket protocol | Carries request headers, handles, metadata, inline bytes, and shared-memory file descriptors. | [protocol.h](protocol.h) |
| IREE runtime and HAL | Resolve handles to buffer views and sessions, then execute through the Vulkan driver. | [worker_buffers.c](worker_buffers.c) |

The build fetches `pjrt_c_api.h` for the pinned XLA revision under `build/pjrt-deps/`. Read it alongside the plugin's private object and lock definitions. [Build script](build.py) · [Internal types](plugin_internal.h)

## Trace one JIT call

```python
import jax
import numpy as np

device, = jax.devices("mali")
x = jax.device_put(np.array([1, 2], dtype=np.float32), device)
twice = jax.jit(lambda x: x + x)
y = twice(x)
z = twice(y)
z.block_until_ready()
print(np.asarray(z))  # [4. 8.]
```

1. **Discover the device.** `initialize()` registers the Mali backend. `client_create()` checks the handshake and starts the dispatch and callback threads. The worker enumerates devices through the IREE Vulkan driver and creates the selected physical device by its HAL ID. [Python registration](jax_plugins/mali/__init__.py) · [Plugin](plugin.c) · [Worker](worker.c)
2. **Upload `x`.** `client_buffer_from_host()` validates dtype, shape, and strides and packs strided inputs when necessary. It sends `MALI_ALLOCATE` and then uploads data inline or through a shared-memory descriptor. The worker owns the IREE buffer view. The client retains its remote handle and metadata. [Host transfer](buffer.c) · [Worker-side allocation](worker_buffers.c)
3. **Compile and load.** `client_compile()` validates XLA options and starts the phone compiler. G57 uses the `mali-g57` target. The worker loads the VMFB with `MALI_LOAD`, finds the exported `main`, and reads its output metadata from `iree.abi.declaration`. Repeated calls with the same signature can reuse the compiled executable. [Compilation](executable.c) · [Output metadata](output_metadata.c)
4. **Submit `y` and `z`.** `loaded_execute()` creates output objects and pending events, retains the resources, and queues the job. The dispatch thread waits for input resources and sends `MALI_EXECUTE`. The worker runs `execute_module()` and returns output handles. The completion path publishes them and signals the event. `z` can be queued while `y` is still pending. [Submission](executable.c) · [Dispatch and completion](async.c) · [Execution](worker_buffers.c)
5. **Wait and read back.** `block_until_ready()` awaits the PJRT event. `download()` waits for the producer before locking the socket and requesting a host readback. Read back only after the output has a remote handle. [Events](async.c) · [Readback](buffer.c)

For the protocol path, read `exchange_fd()` in `buffer.c` and `serve_buffers()` in `worker_buffers.c` together. Execute requests carry executable and input buffer IDs, so device-resident intermediate tensors can feed the next computation through handles. [Client exchange](buffer.c) · [Worker request loop](worker_buffers.c)

## Ownership, locking, and completion

| Object | What it owns | Release point |
|---|---|---|
| `PJRT_Buffer` | Tensor metadata and a reference to `mali_resource` | `delete_resource()` removes the public object reference. A queued job holds its own reference. |
| `mali_resource` | Remote handle, reference count, release operation, and ready event | The last reference sends `MALI_RELEASE` or `MALI_UNLOAD`. |
| `mali_execution` | Input, output, executable, and event references for one queued call | The dispatch thread releases them after completion. |
| `PJRT_Event` | Completion state, status, wait condition, and callbacks | The last event reference releases the object. |
| `executable_image` | VMFB bytes, compatibility fields, and checksum | The image has an independent reference count. Reloading creates a handle in the new worker connection. |

Follow the `retain_resource()` calls from `loaded_execute()` to the matching releases in `dispatch_main()`. `dispatch_lock` guards the job queue and the public resource pointers. `worker_lock` keeps socket requests and replies paired. Pending `OnReady` callbacks run on a separate thread and can wait for subsequent work while the dispatch thread proceeds. [Objects and locks](plugin_internal.h) · [Resource management](async.c) · [Executable images](executable_image.c)

Each worker invocation waits for its IREE call. Python can submit work asynchronously through the dispatch queue. The separate `--fences` test exercises device submission with an unsignaled start fence. On the Y36m, IREE v3.11.0 waits until the watchdog releases that fence, then produces the correct output and returns probe status `3`. A return of `0` indicates submission completed before the start fence signaled. [Fence probe](fence_probe.c) · [Reproduction notes](BUGS.md)

## Find the source files

| File | What to inspect |
|---|---|
| [plugin.c](plugin.c) | `GetPjrtApi()`, the callback table, device attributes, and error creation. |
| [compile_options.c](compile_options.c) | `validate_compile_options()` and the protobuf parser for a single replica, partition, and device. |
| [output_metadata.c](output_metadata.c) | Static shapes and types, including unsigned types carried in IREE ABI encodings. |
| [handle_table.c](handle_table.c) | Connection-local hash tables for buffers and executables. |
| [worker_buffers.c](worker_buffers.c) | Allocation, transfer, executable loading, dispatch, and cleanup. |
| [bootstrap.py](bootstrap.py) · [build.py](build.py) | Pinned host dependencies, Zig build, Android worker build, and package assembly. |
| [run_on_phone.sh](run_on_phone.sh) · [phone_python.py](phone_python.py) | glibc and Python environment, private worker lifecycle, and script entry points. |
| [smoke.py](smoke.py) · [abi_smoke.c](abi_smoke.c) | Phone validation for transfers, JIT training, the C ABI, pending events, and cache reloads. |
| [Standalone bring-up](../bringup/README.md) | Direct IREE and Vulkan diagnostics plus the small training fixture copied into the phone bundle. |
| [VS Code launch](../.vscode/launch.json) · [Debug setup](../.vscode/phone_debug.py) | Host Python and phone debugger configuration, artifact staging, and ADB port forwarding. |

## Step through on the phone

Use the installed workspace and push a matching build as described in the backend setup. [Build and check](README.md#build-and-check)

```powershell
$deviceDir = $env:JAX_MALI_PHONE_DIR
if (!$deviceDir) { $deviceDir = '/data/local/tmp/jax-mali-android-arm64' }
adb shell -T sh "$deviceDir/pjrt/run_on_phone.sh" --abi
adb shell -T sh "$deviceDir/pjrt/run_on_phone.sh" --async
```

- To inspect JAX's C callbacks, break on `client_create()` and `loaded_execute()` in the phone Python configuration. Inspect the argument lists and completion events. [VS Code setup](README.md#debug-with-vs-code)
- To see what reaches the GPU, break on `load_module()` or `execute_module()` on the Android worker and inspect input handles, IREE status, and output views. Use the manual worker launch to stop in `open_vulkan()`. [Manual LLDB setup](README.md#debug-manually-with-lldb-and-adb)
- To verify queued resource ownership, read `check_async()` in the C ABI test. It pauses the worker, queues dependent jobs, releases public input and executable handles, then resumes and verifies the results. [Async validation](abi_smoke.c)
- To follow cache reload, start at `check_cache()` and inspect `executable_serialize()`, `read_serialized_image()`, and `load_image()`. The loading process disables the compiler and executes the saved image. [Cache smoke test](smoke.py) · [Python example](README.md#reuse-a-compiled-executable-after-restart)
