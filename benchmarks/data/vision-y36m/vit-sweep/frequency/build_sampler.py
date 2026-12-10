"""Build the Android arm64 HWCPipe GPU frequency sampler into build/vit-frequency/."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
NDK_BIN = Path(r"D:\files\.gpu-android-tools\android-ndk-r30\toolchains\llvm\prebuilt\windows-x86_64\bin")
SYSROOT = Path(r"D:\files\.gpu-android-tools\android-ndk-r30\toolchains\llvm\prebuilt\windows-x86_64\sysroot")
HWCPIPE_SRC = ROOT / "build/arm-gpu-profile/libGPUCounters-2.5.1"
HWCPIPE_BUILD = ROOT / "build/arm-gpu-profile/android"


def build():
    out_dir = ROOT / "build/vit-frequency"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / "gpu_freq_sampler"
    cmd = [
        str(NDK_BIN / "clang++.exe"),
        "--target=aarch64-none-linux-android26",
        f"--sysroot={SYSROOT.as_posix()}",
        "-DANDROID",
        "-O3",
        "-DNDEBUG",
        "-std=c++14",
        "-fPIE",
        "-fno-exceptions",
        "-fno-rtti",
        f"-I{(HWCPIPE_SRC / 'hwcpipe/include').as_posix()}",
        f"-I{(HWCPIPE_SRC / 'backend/device/src').as_posix()}",
        f"-I{(HWCPIPE_SRC / 'backend/device/include').as_posix()}",
        str(HERE / "gpu_freq_sampler.cpp"),
        str(HWCPIPE_BUILD / "hwcpipe/libhwcpipe.a"),
        str(HWCPIPE_BUILD / "backend/device/libdevice.a"),
        "-static-libstdc++",
        "-latomic",
        "-lm",
        "-o",
        str(out_bin),
    ]
    subprocess.run(cmd, check=True)
    return out_bin


if __name__ == "__main__":
    binary = build()
    print(f"Built {binary}", flush=True)
