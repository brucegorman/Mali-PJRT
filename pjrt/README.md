# Mali PJRT backend

This backend lets JAX 0.6.1 compile and run single-device JIT workloads on a Mali GPU. On the phone, the Linux arm64 PJRT plugin connects to an Android worker over an abstract Unix socket. IREE compiles StableHLO into a VMFB on the phone, and the worker executes it on Vulkan. JAX exposes the device through `jax.devices("mali")`.

[Source reading guide](READING_GUIDE.md) · [Bug and reproduction log](BUGS.md) · [Benchmarks](../benchmarks/README.md)

## Build the offline bundle

Run `pjrt/build.py` as described below. With the matching arm64 archives and wheels in `build/phone-assets`, create the phone bundle from the repository root.

```powershell
python pjrt/package_phone.py
```

`build/jax-mali-android-arm64.tar` contains the Linux arm64 PJRT plugin, the native Android worker, the pinned Python and IREE compiler environment, and the launcher. `--package`, `--assets`, and `--output` override the default paths. [Install and run your own script](../README.md#install-the-offline-android-bundle)

## Build and check

Run the Windows bootstrap to prepare Zig, the Android NDK, and IREE with its host generators. Set `JAX_MALI_PHONE_DIR` to your installed phone workspace if it differs from the default. Run the commands below from the repository root. [Host prerequisites](../README.md#build-and-test-from-source) · [Set up the phone](../README.md#install-the-offline-android-bundle)

```powershell
adb devices -l
python pjrt/bootstrap.py
$deviceDir = $env:JAX_MALI_PHONE_DIR
if (!$deviceDir) { $deviceDir = '/data/local/tmp/jax-mali-android-arm64' }
adb push build/pjrt "$deviceDir/"
adb shell -T sh "$deviceDir/pjrt/run_on_phone.sh"
```

The build fetches and verifies the PJRT header from the XLA revision used by JAX 0.6.1. The plugin targets glibc 2.28, and the worker targets Android API 29. After bootstrap, use `python pjrt/build.py` for incremental builds and pass `--ndk`, `--iree`, `--host-bin`, or `--zig` for prepared tool locations.

The default smoke run covers upload, readback, host buffer lifetime, dense and strided inputs, static output metadata, JIT, and training. The training check executes two eight-step updates with intermediate weights resident on Mali and reduces loss from 14.500000 to 0.202128.

Add one of the following flags to the same `run_on_phone.sh` command.

| Flag | What the check exercises |
|---|---|
| `--abi` | Output shapes and dtypes before execution, plus rejection of malformed compile options, extra replicas or partitions, an invalid device assignment, and custom XLA debug options. |
| `--async` | Two dependent executions with the worker paused. The test verifies pending events and output metadata, releases the original input and executable handles, resumes the worker, and checks the readback and a completion callback. |
| `--cache` | Saves an executable and loads it in a fresh process with the compiler path unset. The test rejects altered images and runs the valid image twice. |
| `--missing-worker` | Backend initialization fails with an error when the worker is absent. |
| `--disconnect` | Two queued dependent calls and a readback report `UNAVAILABLE` with operation context after the worker exits. |
| `--fences` | Checks whether the pinned IREE Vulkan runtime can return from submission while its start fence is still pending. |

### Probe Vulkan fence submission

The phone compiles two StableHLO exports with `--iree-execution-model=async-external`. The worker calls each export with wait and signal fences, passes the first output directly to the second call, and checks the final result `[5, 7, 9, 11]`.

The start fence begins unsignaled. The probe releases it when both calls have returned with their completion fences pending. A one-second watchdog also releases the gate if submission blocks. Exit `0` confirms pending returns. Exit `3` means the watchdog opened the gate and the numerical result was correct. The pinned runtime on the Y36m returns `3`. `submit_first_ms` includes any watchdog delay. `final_wait_ms` measures the wait after the start fence opens.

## Backend behavior

The tested Y36m exposes one `Mali-G57 MC2` device with Vulkan 1.1.177. The backend supports dense row-major buffers, strided host uploads, and byte-aligned types such as FP16, FP32, int32, and bool. Use `jax.device_put(x, mali)` to upload and `np.asarray(x_on_mali)` to read back. On G57, the plugin selects IREE's `mali-g57` target. That target passed the FP16 JIT checks after the generic Vulkan target produced incorrect FP16 results in the direct IREE runner.

The plugin accepts the pinned JAX defaults and a single assignment to device 0. Custom compiler overrides, explicit XLA layouts, multi-device options, and unsupported output signatures return errors. PJRT reports output shapes and dtypes before execution and checks them against the returned buffers.

IREE manages Vulkan allocation and transfer. The plugin returns pending output handles and a completion event when it enqueues a call. A dispatch thread sends requests in FIFO order, so a pending output can feed a later call. Jobs retain their inputs, outputs, and executables through completion. `Await` waits for the event, and pending `OnReady` callbacks run on a separate thread. Worker errors complete the event with an error and propagate to dependent calls. Host transfers are synchronous. A readback waits for its producer before acquiring the socket lock. Each worker runs one IREE invocation at a time. Host send/receive callbacks and distributed execution are outside the current backend scope.

Protocol 7 transfers buffers up to 64 KiB inline. Larger transfers pass a sealed shared-memory descriptor for up to 16 MiB per request and perform one HAL transfer per request. The plugin falls back to inline chunks when shared memory is unavailable. A 4 MiB transfer therefore takes one request with shared memory. Update the plugin and worker together. Worker buffer and executable IDs have separate hash tables scoped to the connection. Device discovery and creation use the same IREE-owned Vulkan instance and physical device ID.

### Source map

| File | Responsibility |
|---|---|
| [jax_plugins/mali/__init__.py](jax_plugins/mali/__init__.py) | Registers the backend and loads `libpjrt_mali.so`. |
| [plugin.c](plugin.c) | Exposes the PJRT API table through `GetPjrtApi()` and initializes the device metadata in `client_create()`. |
| [executable.c](executable.c) | Compiles StableHLO, loads the VMFB, and queues execution requests. |
| [buffer.c](buffer.c) | Transfers buffers and exposes their metadata and readiness. |
| [async.c](async.c) | Owns the FIFO queue, completion events, callback thread, and in-flight references. |
| [worker.c](worker.c) | Opens Vulkan in `open_vulkan()` and handles the client's requests in `serve_client()`. |
| [worker_buffers.c](worker_buffers.c) | Manages Vulkan HAL buffer views and IREE execution sessions. |
| [handle_table.c](handle_table.c) | Indexes live worker objects by their connection-local handles. |
| [compile_options.c](compile_options.c) | Validates the pinned XLA options and device assignment. |
| [output_metadata.c](output_metadata.c) | Reads static output shapes and dtypes from IREE reflection, including unsigned types from the ABI encoding. |
| [executable_image.c](executable_image.c) | Writes and validates the versioned executable image. |
| [protocol.h](protocol.h) | Defines the worker protocol for device metadata, buffers, and executables. |

## Reuse a compiled executable after restart

With `weights`, `inputs`, and `targets` on Mali, compile the training fixture and save its executable image.

```python
from pathlib import Path

import jax
from training_fixture import train_eight_steps

compiled = jax.jit(train_eight_steps).lower(weights, inputs, targets).compile()
device = weights.device
Path("train.malivmfb").write_bytes(
    device.client.serialize_executable(compiled.runtime_executable())
)
```

Start a fresh Python process with its worker running. Upload the inputs to that process's Mali device, then load and execute the image.

```python
from pathlib import Path

import jax

device, = jax.devices("mali")
executable = device.client.deserialize_executable(
    Path("train.malivmfb").read_bytes(), executable_devices=[device]
)
weights, = executable.execute([weights, inputs, targets])
```

The loader checks the image format version, IREE revision, Vulkan driver, pipeline cache UUID, and VMFB checksum. Use explicit serialization with JAX 0.6.1, whose automatic cache allowlist excludes this backend.

## Debug with VS Code

Open the repository root in VS Code. The launch configurations use `.venv/Scripts/python.exe`. If VS Code remembered another interpreter, select the project environment with **Python: Select Interpreter**.

| Run and Debug configuration | Where to break |
|---|---|
| `Python: CPU training smoke` | Break in `train_step()` to inspect `bringup/training_fixture.py` on the host. |
| `Mali phone: PJRT plugin in Python` | Break in `client_create()` or `loaded_execute()`. Press F5 at the initial stop. |
| `Mali phone: Android worker` | Break in request handling after `serve_client()` starts, or in `execute_module()`. Press F5, then run **Tasks: Run Task** and choose **Mali phone: run client against debug worker**. Use the manual launch below to break in `open_vulkan()` before the worker opens Vulkan. |

The phone configurations build and push `build/pjrt-vscode` with symbols, start Android `lldb-server`, and forward host port `49185`. Run one phone debug session at a time. If the phone workspace differs from the configured default, set `JAX_MALI_PHONE_DIR` in the environment before launching VS Code.

## Debug manually with LLDB and ADB

ADB transfers files and forwards ports. The host LLDB reads local debug symbols, and the arm64 `lldb-server` controls the process on the phone. Use binaries from the same build on both devices.

### Prepare the debug bundle

Run from the repository root. If an existing debugger has the output bundle open, choose a fresh build output directory with `--output` and use its name in the commands below.

```powershell
adb devices -l
python pjrt/build.py --debug
$deviceDir = $env:JAX_MALI_PHONE_DIR
if (!$deviceDir) { $deviceDir = '/data/local/tmp/jax-mali-android-arm64' }
$ndk = $env:ANDROID_NDK_HOME
if (!$ndk) { $ndk = (Resolve-Path build/pjrt-deps/android-ndk-r30).Path }
$llvm = "$ndk/toolchains/llvm/prebuilt/windows-x86_64"
adb push build/pjrt-debug "$deviceDir/"
adb push "$llvm/lib/clang/21/lib/linux/aarch64/lldb-server" "$deviceDir/"
adb shell chmod 700 "$deviceDir/lldb-server" "$deviceDir/pjrt-debug/mali_worker"
```

If ADB shows `unauthorized`, accept the USB debugging prompt on the phone.

### Debug the Android worker

In the first PowerShell terminal, start the worker under `lldb-server`. Keep this terminal open while the server waits for LLDB.

```powershell
adb forward --no-rebind tcp:49183 tcp:49183
adb shell -T "$deviceDir/lldb-server" gdbserver 127.0.0.1:49183 -- "$deviceDir/pjrt-debug/mali_worker" mali-debug-lldb
```

In a second PowerShell terminal, set `$llvm` as above and start LLDB with the local worker binary.

```powershell
& "$llvm/bin/lldb.exe" build/pjrt-debug/mali_worker
```

```text
breakpoint set --name open_vulkan
gdb-remote 127.0.0.1:49183
continue
thread backtrace
frame variable vulkan
next
```

Step over `iree_hal_driver_registry_try_create()` to follow Vulkan driver creation, then inspect the selected physical device in `open_vulkan()`. Use `next` to step over, `step` to step in, `finish` to return from a function, and `bt` to print the stack. To end the session, enter `process kill` and `quit` in LLDB, then run `adb forward --remove tcp:49183` in PowerShell.

### Debug the PJRT plugin inside phone Python

JAX loads the C plugin into the phone's glibc Python process. Start that process under `lldb-server` and set a pending breakpoint for `libpjrt_mali.so`.

In PowerShell, use the same `$deviceDir` as above.

```powershell
adb pull "$deviceDir/glibc/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1" build/ld-linux-aarch64.so.1
adb forward --no-rebind tcp:49184 tcp:49184
adb shell
```

In the phone shell, start the worker. Set `root` to the same phone workspace used in PowerShell.

```sh
root=/data/local/tmp/jax-mali-android-arm64
p="$root/pjrt-debug"
glibc="$root/glibc/usr/lib/aarch64-linux-gnu"
export MALI_PJRT_SOCKET="mali-lldb-$$" JAX_PLATFORMS=mali
export PYTHONHOME="$root/python" PYTHONPATH="$p:$root/site-packages"
"$p/mali_worker" "$MALI_PJRT_SOCKET" &
```

Once the worker prints `READY`, start Python.

```sh
"$root/lldb-server" gdbserver 127.0.0.1:49184 -- \
    "$glibc/ld-linux-aarch64.so.1" --library-path "$glibc:$PYTHONHOME/lib" \
    "$PYTHONHOME/bin/python3.11" -c 'import jax; print(jax.devices("mali"))'
```

In a second PowerShell terminal, set `$llvm` as above and start LLDB.

```powershell
& "$llvm/bin/lldb.exe" build/ld-linux-aarch64.so.1
```

```text
settings set target.exec-search-paths build/pjrt-debug/jax_plugins/mali
breakpoint set --name client_create --shlib libpjrt_mali.so
gdb-remote 127.0.0.1:49184
```

If LLDB first stops at the startup signal, enter `continue`. At the `client_create()` breakpoint, use `thread backtrace` and `frame variable args`. On the tested phone, Python prints `[Mali-G57 MC2]` after continuing. To inspect transfers, break in `client_buffer_from_host()` for `jax.device_put()` or `buffer_to_host()` for `np.asarray()`. End the debug session and remove the forward with `adb forward --remove tcp:49184`.

## Production checklist

- [x] Validate the client's UID before the protocol handshake. The worker checks `SO_PEERCRED` against its effective UID and keeps listening after a rejection. Run the worker and client under the same dedicated UID.
- [ ] Where processes share a UID and require isolation, pass a private connection from a trusted launcher to the intended worker and client.
- [ ] Restrict VMFB loading to the authorized producer before accepting requests from less trusted clients. `MALI_LOAD` currently opens the supplied path with the worker's filesystem permissions.
