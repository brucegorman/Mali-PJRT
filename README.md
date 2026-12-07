# JAX on Mali

JAX traces models and IREE compiles them on the phone's arm64 CPU. The Android worker executes the resulting graph on Mali through the phone's native Vulkan driver. Python and the IREE compiler use a bundled glibc loader. The offline bundle runs ordinary Python scripts with JAX's `mali` backend.

## Install the offline Android bundle

Use an arm64 Android phone with API 29 or newer and a compatible Mali Vulkan driver. The bundle pins Python 3.11, JAX and jaxlib 0.6.1, and IREE 3.11.0. Setup runs offline and checks device discovery, buffer transfers, JIT, and training. [Build the bundle](pjrt/README.md#build-the-offline-bundle)

Obtain `jax-mali-android-arm64.tar` from a release or a local build. From PowerShell, upload and install it in a fresh device directory. [GitHub Releases](https://github.com/brucegorman/Mali-PJRT/releases)

```powershell
$archive = 'build/jax-mali-android-arm64.tar'
$deviceDir = (adb shell mktemp -d /data/local/tmp/jax-mali.XXXXXX).Trim()
adb push $archive "$deviceDir/bundle.tar"
adb shell -T "tar -xf '$deviceDir/bundle.tar' -C '$deviceDir' && sh '$deviceDir/jax-mali-android-arm64/install.sh'"
$env:JAX_MALI_PHONE_DIR = "$deviceDir/jax-mali-android-arm64"
```

Run your script with the included launcher. It starts a worker for the Python process and selects `mali` as JAX's default backend. It forwards Python options such as `-m` and `-c` and returns the Python process's exit status.

```powershell
adb push model.py "$deviceDir/model.py"
adb shell -T "$deviceDir/jax-mali-android-arm64/mali-python" "$deviceDir/model.py"
```

```python
import jax
import jax.numpy as jnp

print(jax.devices("mali"))
x = jnp.arange(4, dtype=jnp.float32)
print(jax.jit(lambda v: v * v)(x).block_until_ready())
```

## Build and test from source

On Windows x64, put Python 3.11, Git, CMake, Ninja, and MinGW `gcc` and `g++` on `PATH`. The bootstrap prepares the pinned Zig, Android NDK r30, IREE checkout and host generators, then builds the PJRT plugin and Android worker. Reuse an existing NDK with `ANDROID_NDK_HOME`. Set `JAX_MALI_ZIG` to use an existing Zig executable. [Android NDK downloads](https://developer.android.com/ndk/downloads) · [Zig 0.15.2](https://ziglang.org/download/)

```powershell
python pjrt/bootstrap.py
python -m pip install -r requirements.txt
python -m unittest discover -s benchmarks -p 'test_*.py'
```

Pass `--bundle` to package with the pinned arm64 archives and wheels in `build/phone-assets`. Building the worker and plugin requires neither a phone nor those runtime assets. For an installed phone workspace, `JAX_MALI_PHONE_DIR` selects its root for benchmarks and debugging. The default is `/data/local/tmp/jax-mali-android-arm64`. [Backend build and validation](pjrt/README.md#build-and-check)

## Read the implementation and benchmark results

- Follow device discovery, JIT, the worker protocol, and debugging in the [source reading guide](pjrt/READING_GUIDE.md).
- Reproduce the training, GEMM, Qwen, and power measurements through the [benchmark suite](benchmarks/README.md).
- Run IREE and Vulkan without PJRT using the [standalone bring-up tools](bringup/README.md).
