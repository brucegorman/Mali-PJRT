"""Time the 96-step Y36m training graph with an opt-in Vulkan timestamp worker."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import uuid

from run_y36m import ROOT, write_json


def add_timestamp_hooks(text, header):
    def replace(before, after):
        nonlocal text
        if text.count(before) != 1:
            raise RuntimeError(f"Pinned IREE source anchor changed: {before[:60]}")
        text = text.replace(before, after, 1)

    replace("// Command buffer implementation", "struct MaliTimestampProfile;\n\n// Command buffer implementation")
    replace("  DynamicSymbols* syms;", "  DynamicSymbols* syms;\n  MaliTimestampProfile* mali_profile;")
    replace("} iree_hal_vulkan_direct_command_buffer_t;",
            "} iree_hal_vulkan_direct_command_buffer_t;\n\n" + header.rstrip())
    replace("    command_buffer->handle = handle;", "    command_buffer->handle = handle;\n"
            "    command_buffer->mali_profile = nullptr;")
    replace("  command_buffer->command_pool->Free(command_buffer->handle);",
            "  mali_timestamp_collect(command_buffer);\n"
            "  command_buffer->command_pool->Free(command_buffer->handle);")
    replace('                     "vkBeginCommandBuffer");', '                     "vkBeginCommandBuffer");\n'
            "  IREE_RETURN_IF_ERROR(mali_timestamp_begin(command_buffer));")
    replace("  region.size = target_ref.length;", "  region.size = target_ref.length;\n"
            "  IREE_RETURN_IF_ERROR(mali_timestamp_before(command_buffer, region.size));")
    replace("                                        target_device_buffer, 1, &region);",
            "                                        target_device_buffer, 1, &region);\n"
            "  mali_timestamp_after(command_buffer);")
    replace("      command_buffer->handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->handle);\n",
            "      command_buffer->handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->handle);\n"
            "  IREE_RETURN_IF_ERROR(mali_timestamp_before(command_buffer, 0));\n")
    replace("        config.workgroup_count[1], config.workgroup_count[2]);\n  }",
            "        config.workgroup_count[1], config.workgroup_count[2]);\n  }\n"
            "  mali_timestamp_after(command_buffer);")
    return text


@contextmanager
def instrumented_iree(iree):
    source = iree / "runtime/src/iree/hal/drivers/vulkan/direct_command_buffer.cc"
    original = source.read_bytes()
    if b"MaliTimestampProfile" in original:
        raise RuntimeError(f"Timestamp instrumentation is already present in {source}")
    header = Path(__file__).with_name("vulkan_timestamps.h").read_text(encoding="utf-8")
    patch = add_timestamp_hooks(original.decode("utf-8").replace("\r\n", "\n"), header).encode("utf-8")
    source.write_bytes(patch)
    try:
        yield
    finally:
        if source.read_bytes() != patch:
            raise RuntimeError(f"IREE source changed during the profiling build: {source}")
        source.write_bytes(original)


COUNT_FIELDS = ("dispatches", "copies", "copy_bytes", "compute_ns", "copy_ns")


def samples(text):
    blocks = []
    pending = None
    for line in text.splitlines():
        if line.startswith("MALI_PROFILE_BEGIN "):
            number = int(line.split()[1])
            if pending is not None or number != len(blocks) + 1:
                raise RuntimeError(f"Unexpected timing block: {line}")
            pending = dict.fromkeys(COUNT_FIELDS, 0)
        elif pending is not None and line.startswith("MALI_TIMESTAMPS_ERROR "):
            raise RuntimeError(f"Vulkan could not retrieve measured timestamps: {line}")
        elif pending is not None and line.startswith("MALI_TIMESTAMPS "):
            for field, value in zip(COUNT_FIELDS, map(int, line.split()[1:]), strict=True):
                pending[field] += value
        elif line.startswith("MALI_PROFILE_END "):
            _, number, wall_ns = line.split()
            if pending is None or int(number) != len(blocks) + 1:
                raise RuntimeError(f"Unexpected timing block end: {line}")
            blocks.append({"block": int(number), "wall_ns": int(wall_ns), **pending})
            pending = None
    if pending is not None or len(blocks) != 12:
        raise RuntimeError(f"Expected 12 complete blocks, got {len(blocks)}")
    for block in blocks:
        if block["dispatches"] != 8 * 21 or block["copies"] < 8 * 12 or not block["compute_ns"]:
            raise RuntimeError(f"Incomplete GPU timings: {block}")
    totals = {field: sum(block[field] for block in blocks) for field in ("wall_ns", *COUNT_FIELDS)}
    totals["compute_fraction"] = totals["compute_ns"] / totals["wall_ns"]
    totals["copy_fraction"] = totals["copy_ns"] / totals["wall_ns"]
    totals["outside_timestamp_pairs_ns"] = totals["wall_ns"] - totals["compute_ns"] - totals["copy_ns"]
    return {"blocks": blocks, "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phone-root", default="/data/local/tmp/jax-mali-train.qCUUWZ")
    parser.add_argument("--iree", type=Path, default=ROOT / "build/iree-3.11-src")
    parser.add_argument("--zig", type=Path, default=ROOT / "build/pjrt-deps/zig-x86_64-windows-0.15.2/zig.exe")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--package", type=Path, help="Reuse a package from --prepare-only")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.package is not None)
    package = args.package.resolve() if args.package else output / f"pjrt-timestamps-{uuid.uuid4().hex[:8]}"
    if args.package is None:
        with instrumented_iree(args.iree.resolve()):
            subprocess.run([sys.executable, "pjrt/build.py", "--zig", str(args.zig.resolve()),
                            "--iree", str(args.iree.resolve()), "--output", str(package)], cwd=ROOT, check=True)
        shutil.copyfile(package / "smoke.py", package / "pjrt_smoke.py")
        shutil.copyfile(ROOT / "benchmarks/valhall_ranker.py", package / "smoke.py")
        shutil.copyfile(ROOT / "benchmarks/data/valhall-y36m/reuse-gradients.mlir",
                        package / "reuse-gradients.mlir")
    if args.prepare_only:
        print(package)
        return

    subprocess.run(["adb", "push", str(package), args.phone_root + "/"], check=True)
    remote = args.phone_root + "/" + package.name
    base = ["env", f"MALI_IREE_TUNING_SPEC={remote}/reuse-gradients.mlir"]
    workload = ["sh", remote + "/run_on_phone.sh", "mali", "mixed"]
    for label, flags in (("control", []), ("profile", ["MALI_VULKAN_TIMESTAMPS=1"])):
        with (output / f"{label}.log").open("w", encoding="utf-8") as log:
            subprocess.run(["adb", "shell", "-T", shlex.join(base + flags + workload)],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    report = samples((output / "profile.log").read_text(encoding="utf-8"))
    control = (output / "control.log").read_text(encoding="utf-8")
    report["control_wall_s"] = float(re.search(r"total_train_s=([\d.]+)", control)[1])
    write_json(output / "profile.json", report)


if __name__ == "__main__":
    main()
