"""Prepare the pinned Windows x64 build tools and build Mali PJRT."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from zipfile import ZipFile

from host_config import HOST_BIN, IREE_REVISION, IREE_SOURCE, NDK_CACHE, NDK_REVISION, ROOT, ZIG_CACHE, default_ndk


def install_zip(url, algorithm, expected, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        work = Path(directory)
        archive = work / "download.zip"
        print(f"Downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        with archive.open("rb") as source:
            if hashlib.file_digest(source, algorithm).hexdigest() != expected:
                raise RuntimeError(f"Checksum mismatch for {url}")
        with ZipFile(archive) as source:
            source.extractall(work)
        (work / target.name).rename(target)


def run(*args):
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def prepare_iree():
    if not (IREE_SOURCE / ".git").exists():
        run("git", "init", IREE_SOURCE)
    current = subprocess.run(["git", "-C", IREE_SOURCE, "rev-parse", "--verify", "HEAD"],
                             text=True, capture_output=True)
    if current.returncode:
        run("git", "-C", IREE_SOURCE, "fetch", "--depth", "1", "https://github.com/iree-org/iree.git", IREE_REVISION)
        run("git", "-C", IREE_SOURCE, "checkout", "--detach", IREE_REVISION)
    actual = subprocess.check_output(["git", "-C", IREE_SOURCE, "rev-parse", "HEAD"], text=True).strip()
    if actual != IREE_REVISION:
        raise RuntimeError(f"Expected IREE {IREE_REVISION} in {IREE_SOURCE}, found {actual}")
    run("git", "-C", IREE_SOURCE, "submodule", "update", "--init", "--depth", "1",
        "third_party/flatcc", "third_party/vulkan_headers", "third_party/benchmark", "third_party/printf")


def prepare_generators():
    flatcc = IREE_SOURCE / "third_party/flatcc"
    flatcc_build = ROOT / "build/flatcc-3.11-host"
    HOST_BIN.mkdir(parents=True, exist_ok=True)
    run("cmake", "-S", flatcc, "-B", flatcc_build, "-G", "Ninja", "-DCMAKE_C_COMPILER=gcc",
        "-DCMAKE_BUILD_TYPE=Release", "-DFLATCC_TEST=OFF", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5")
    run("cmake", "--build", flatcc_build, "--target", "flatcc_cli")
    shutil.copy2(flatcc / "bin/flatcc.exe", HOST_BIN / "iree-flatcc-cli.exe")
    run("g++", "-O2", "-std=c++17", IREE_SOURCE / "build_tools/embed_data/iree-c-embed-data-main.cc",
        "-o", HOST_BIN / "iree-c-embed-data.exe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ndk", type=Path, default=default_ndk())
    parser.add_argument("--zig", type=Path, default=Path(os.environ.get("JAX_MALI_ZIG") or ZIG_CACHE))
    parser.add_argument("--output", type=Path, default=ROOT / "build/pjrt")
    parser.add_argument("--bundle", action="store_true", help="Package the build with existing build/phone-assets")
    args = parser.parse_args()
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        parser.error("This bootstrap targets Windows x64. Use pjrt/build.py with prepared tools on other hosts.")
    missing = [name for name in ("git", "cmake", "ninja", "gcc", "g++") if shutil.which(name) is None]
    if missing:
        parser.error("Install these host tools and add them to PATH: " + ", ".join(missing))
    if not args.zig.is_file():
        if args.zig != ZIG_CACHE:
            parser.error(f"Zig not found: {args.zig}")
        install_zip("https://ziglang.org/download/0.15.2/zig-x86_64-windows-0.15.2.zip", "sha256",
                    "3a0ed1e8799a2f8ce2a6e6290a9ff22e6906f8227865911fb7ddedc3cc14cb0c", ZIG_CACHE.parent)
    if not (args.ndk / "source.properties").is_file():
        if args.ndk != NDK_CACHE:
            parser.error(f"NDK not found: {args.ndk}")
        install_zip("https://dl.google.com/android/repository/android-ndk-r30-windows.zip", "sha1",
                    "9bf167a1985fa7d4a036186b78f702eab9179408", NDK_CACHE)
    properties = dict(line.strip().split(" = ", 1) for line in
                      (args.ndk / "source.properties").read_text().splitlines() if " = " in line)
    if properties.get("Pkg.Revision") != NDK_REVISION:
        parser.error(f"Expected NDK {NDK_REVISION} in {args.ndk}")
    prepare_iree()
    prepare_generators()
    run(sys.executable, ROOT / "pjrt/build.py", "--zig", args.zig.resolve(), "--ndk", args.ndk.resolve(),
        "--output", args.output.resolve())
    if args.bundle:
        run(sys.executable, ROOT / "pjrt/package_phone.py", "--package", args.output.resolve())


if __name__ == "__main__":
    main()
