"""Paths shared by the Windows build, benchmark and debug entry points."""

import os
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
IREE_SOURCE = ROOT / "build/iree-3.11-src"
IREE_REVISION = "e4a3b0405d7d23554da26403658d0e8c3c5ecf25"
NDK_REVISION = "30.0.16248370"
NDK_CACHE = ROOT / "build/pjrt-deps/android-ndk-r30"
ZIG_CACHE = ROOT / "build/pjrt-deps/zig-x86_64-windows-0.15.2/zig.exe"
HOST_BIN = ROOT / "build/host-bin"


def default_zig():
    return os.environ.get("JAX_MALI_ZIG") or (str(ZIG_CACHE) if ZIG_CACHE.is_file() else shutil.which("zig"))


def default_ndk():
    return Path(os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_ROOT") or NDK_CACHE)


def phone_root():
    return os.environ.get("JAX_MALI_PHONE_DIR", "/data/local/tmp/jax-mali-android-arm64").rstrip("/")
