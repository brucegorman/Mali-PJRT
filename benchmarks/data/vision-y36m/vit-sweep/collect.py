"""Capture training Vulkan timestamps and on-phone compiler IR for Tiny ViT."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess

from sweep import HERE, adb, lines_with, run, shell, thermal, wait_cool, write_json
from dispatch import classify, tag_graph


def compile_phase(args, graph, phase, *, debug_info=False, from_flow=False):
    phone = args.phone_dir
    remote = phone / "vit-sweep"
    libs = phone / "glibc/usr/lib/aarch64-linux-gnu"
    loader = libs / "ld-linux-aarch64.so.1"
    libraries = f"{libs}:{phone / 'python/lib'}"
    compiler = phone / "site-packages/iree/compiler/_mlir_libs/iree-compile"
    output = f"{graph.stem}-{phase}.mlir"
    adb("push", graph, remote / graph.name)
    command = ["env", f"MALI_GLIBC_LOADER={loader}", f"MALI_GLIBC_LIBRARIES={libraries}",
               f"MALI_IREE_COMPILER={compiler}", f"IREE_LLVM_EMBEDDED_LINKER_PATH={phone / 'pjrt/iree-lld.sh'}",
               f"TMPDIR={phone / 'tmp'}", loader, "--library-path", libraries, compiler, remote / graph.name,
               "--compile-from=flow" if from_flow else "--iree-input-type=stablehlo", "--iree-hal-target-device=vulkan", "--iree-vulkan-target=mali-g57",
               f"--compile-to={phase}", "-o", remote / output]
    if debug_info:
        command.append("--mlir-print-debuginfo")
    shell(*command)
    adb("pull", remote / output, args.scratch / output)
    return args.scratch / output


def timestamp_rows(text):
    samples = []
    warmup = []
    current = None
    for line in text.splitlines():
        if line.startswith("RESNET_BEGIN "):
            if current is not None:
                raise ValueError("Nested timestamp boundaries")
            current = {"step": int(line.split()[1]), "dispatches": [], "command_buffers": []}
        elif line.startswith("RESNET_KERNEL "):
            _, label, ns = line.split()
            if current is not None:
                current["dispatches"].append([label, int(ns)])
            elif not samples:
                warmup.append([label, int(ns)])
        elif line.startswith("MALI_TIMESTAMPS_ERROR "):
            raise ValueError(line)
        elif current is not None and line.startswith("MALI_TIMESTAMPS "):
            current["command_buffers"].append(list(map(int, line.split()[1:])))
        elif line.startswith("RESNET_END "):
            _, step, ns = line.split()
            assert current["step"] == int(step)
            assert sum(c[0] for c in current["command_buffers"]) == len(current["dispatches"])
            current["wall_ns"] = int(ns)
            samples.append(current)
            current = None
    assert current is None and len(samples) == 7 and len(warmup) == len(samples[0]["dispatches"])
    assert all([d[0] for d in sample["dispatches"]] == [d[0] for d in warmup] for sample in samples)
    return samples


def capture(args, batch, case):
    phone = args.phone_dir
    remote = phone / "vit-sweep"
    adb("push", HERE / "diagnostic_trial.py", phone / "vit_diagnostic_trial.py")
    label = f"profile-b{batch}-{case.removeprefix('mali-')}"
    log = args.scratch / f"{label}.log"
    graph = args.scratch / f"{label}.mlir"
    debug_graph = args.scratch / f"{label}-debug.mlir"
    path = HERE / f"{label}-timestamps.json"
    if path.exists() and graph.is_file() and debug_graph.is_file():
        return label, graph, debug_graph
    before = wait_cool(20, 38)
    power = {"before": shell("dumpsys", "battery").splitlines()}
    command = ["env", "MALI_IREE_TUNING_SPEC=", "MALI_VULKAN_TIMESTAMPS=1", "MALI_ALLOCATOR_STATS=1", "sh",
               phone / "trace-pjrt/run_on_phone.sh", "--python", phone / "vit_diagnostic_trial.py",
               "--model", "tiny-vit", "--platform", "mali", "--precision", case.removeprefix("mali-"),
               "--batch", batch, "--steps", 7, "--eval-examples", 2, "--eval-batch", 2,
               "--data", phone / "cifar10", "--checkpoint", remote / f"{label}.npy",
               "--stablehlo", remote / graph.name, "--profile-dispatches"]
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(["adb", "shell", "-T", shlex.join(map(str, command))], stdout=output,
                       stderr=subprocess.STDOUT, check=True, timeout=1200)
    after = thermal()
    power["after"] = shell("dumpsys", "battery").splitlines()
    for file in (graph, debug_graph):
        adb("pull", remote / file.name, file)
    text = log.read_text(encoding="utf-8")
    result, = lines_with(text, "VISION_RESULT ")
    data = {"platform_fingerprint": shell("getprop", "ro.build.fingerprint").strip(),
            "thermal_before": before, "thermal_after": after, "battery": power, "discarded_warmup": 1,
            "sha256": shell("sha256sum", phone / "trace-pjrt/mali_worker", phone / "vit_diagnostic_trial.py",
                            phone / "vision_trial.py", phone / "vision_models.py",
                            phone / "site-packages/iree/compiler/_mlir_libs/libIREECompiler.so").splitlines(),
            "stablehlo_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(), "result": result,
            "allocator_at_exit": lines_with(text, "MALI_ALLOCATOR_STATS "), "updates": timestamp_rows(text),
            "command_buffer_fields": ["dispatch_count", "explicit_copy_count", "explicit_copy_bytes",
                                      "dispatch_gpu_ns", "explicit_copy_gpu_ns"]}
    write_json(path, data)
    return label, graph, debug_graph


def allocations(config):
    text = config.read_text(encoding="utf-8")
    functions = re.split(r"(?=^  util\.func )", text, flags=re.M)
    return [{"function": part.splitlines()[0], "allocations": [
        {"ir": line.strip(), "bytes": int(re.search(r"\{%c(\d+)(?:_\w+)?\}", line)[1])}
        for line in part.splitlines() if "stream.resource.alloca " in line and "!stream.resource<transient>" in line]}
            for part in functions if "stream.resource.alloca " in part and part.startswith("  util.func ")]


def collect(args):
    result = json.loads((HERE / "sweep-results.json").read_text(encoding="utf-8"))
    rows = {r["batch"]: r for r in result["summary"]}
    if set(rows) != set(result["manifest"]["batches"]):
        raise ValueError("The full sweep is required to select the fastest Mali case")
    eligible = [b for b, row in rows.items() if row["best"]["mali"]]
    fastest = max(eligible, key=lambda b: rows[b]["medians_images_per_s"][rows[b]["best"]["mali"]])
    stats = []
    for batch in dict.fromkeys((8, 16, fastest)):
        for precision in ("fp32", "mixed"):
            graph = args.scratch / f"check-b{batch}-mali-{precision}.mlir"
            config = compile_phase(args, graph, "executable-configurations")
            stats.append({"batch": batch, "precision": precision, "compiler_phase": "executable-configurations",
                          "stablehlo_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
                          "compiler_dump_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                          "functions": allocations(config)})
            write_json(HERE / "allocation-plan.json", stats)
    control = [run(args, 16, steps, "mali-fp32", f"memory-b16-fp32-s{steps}", probe=True) for steps in (1, 8)]
    control.append(result["numerical_24_steps"]["16"]["mali-fp32"])
    write_json(HERE / "memory-steps.json", control)
    for batch in dict.fromkeys((16, fastest)):
        row = rows[batch]
        case = row["best"]["mali"] or max(("mali-fp32", "mali-mixed"), key=row["medians_images_per_s"].__getitem__)
        label, graph, debug_graph = capture(args, batch, case)
        expected = args.scratch / f"check-b{batch}-{case}.mlir"
        assert graph.read_bytes() == expected.read_bytes(), label
        flow = compile_phase(args, graph, "flow")
        tagged_graph = debug_graph.with_name(f"{label}-tagged.mlir")
        dots = tag_graph(debug_graph, tagged_graph)
        tagged_flow = compile_phase(args, tagged_graph, "flow", debug_info=True)
        classify(label, flow, tagged_flow, dots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    collect(parser.parse_args())
