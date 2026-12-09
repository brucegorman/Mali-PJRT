"""Archive pad4 evidence and extract the Mali matmul configurations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
from statistics import median
import subprocess

from analyze_dispatch16 import HERE, capture, read_capture
from analyze_im2col import PAD4, render, rows_for


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stem_samples():
    source = PAD4 / "stem-probe.txt"
    raw = "\n".join(read_capture(source).splitlines())
    sections = re.findall(r"(?ms)^PAD4_ISOLATED_BEGIN (\d+) (\d+)\n(.*?)^PAD4_ISOLATED_END \1 \2 (\d+)", raw)
    result = {"source": source.name, "checks": [json.loads(s) for s in re.findall(r"(?m)^PAD4_ISOLATED_REFERENCE (.+)$", raw)],
              "samples": []}
    for width, repeat, section, wall_ns in sections:
        (name, elapsed), = re.findall(r"(?m)^RESNET_KERNEL (\S+) (\d+)$", section)
        count, copies, size, compute, copy_ns = map(int, re.search(r"(?m)^MALI_TIMESTAMPS (.+)$", section)[1].split())
        assert count == 1 and copies == size == copy_ns == 0 and abs(int(elapsed) - compute) <= 1
        result["samples"].append({"n": int(width), "repeat": int(repeat), "dispatch": name,
                                  "gpu_ns": int(elapsed), "wall_ns": int(wall_ns)})
    assert len(sections) == 14 and {(r["n"], r["repeat"]) for r in result["samples"]} == {
        (n, i) for n in (27, 36) for i in range(1, 8)}
    result["median_gpu_ns"] = {n: median(r["gpu_ns"] for r in result["samples"] if r["n"] == n) for n in (27, 36)}
    return result


MATMUL = re.compile(r"main_dispatch_\d+_matmul_(\d+)x(\d+)x(\d+)_f32")


def codegen(path):
    text = path.read_text(encoding="utf-8")
    records = {}
    for block in re.split(r"(?m)^  hal\.executable private @", text)[1:]:
        decl = next((line.strip() for line in block.splitlines() if "translation_info =" in line and "_matmul_" in line), None)
        if decl is None:
            continue
        match = MATMUL.search(decl)
        if match is None:
            continue
        symbol = match[0]
        m, n, k = map(int, match.groups())
        pipeline = re.search(r"pipeline = (\w+)", decl)[1]
        workgroup = json.loads(re.search(r"workgroup_size = (\[[^]]+\])", decl)[1])
        lowering = next(line.strip() for line in block.splitlines() if "lowering_config =" in line and "linalg." in line)
        tile = re.search(r"tile_sizes = (\[\[.*?\]\])", lowering)
        records[symbol] = {"m": m, "n": n, "k": k, "unaligned": [axis for axis, v in zip("MNK", (m,n,k)) if v % 4],
                           "pipeline": pipeline, "workgroup": workgroup, "tile_sizes": json.loads(tile[1]) if tile else None,
                           "translation_ir": decl, "contraction_ir": lowering}
    order = re.findall(r"(?:stream\.cmd|hal\.command_buffer)\.dispatch[^\n]*?::@(main_dispatch_\w+_f32)", text)
    return {"phase_output_sha256": sha(path), "records": records, "command_order": [n for n in order if n in records]}


def archive(scratch):
    PAD4.mkdir(parents=True, exist_ok=True)
    raw_names = ["dispatch16-measurement.txt", "dispatch16-fingerprints.txt", "stem-probe.txt", "stem-dw-27.mlir", "stem-dw-36.mlir"]
    raw_names += [f"{prefix}-{sensor}-{boundary}.txt" for prefix in ("dispatch16", "stem")
                  for sensor in ("thermal", "battery") for boundary in ("before", "after")]
    for name in raw_names:
        shutil.copyfile(scratch / name, PAD4 / name)
    hlo = PAD4 / "dispatch16-im2col-pad4-stablehlo.mlir"
    shutil.copyfile(scratch / "profile.mlir", hlo)
    flow = scratch / "flow.mlir"
    dispatches = re.findall(r"\bflow\.dispatch @\w+::@(\w+)\(", flow.read_text(encoding="utf-8"))
    write_json(PAD4 / "flow-dispatch-order.json", {"flow_sha256": sha(flow), "dispatches": dispatches})
    target = PAD4 / "dispatch16-im2col-pad4.json"
    capture(PAD4, target, "im2col-pad4, bundled compiler without shim")
    raw = json.loads(target.read_text(encoding="utf-8"))
    render(raw, rows_for(raw, stem_pad4=True), stem_pad4=True)
    write_json(PAD4 / "stem-dispatch-results.json", stem_samples())
    names = {16: (scratch / "executable-configurations.mlir", hlo)}
    for batch in (2, 8):
        config, graph = scratch / f"config-b{batch}.mlir", scratch / f"training-b{batch}.mlir"
        if config.exists() and graph.exists():
            names[batch] = config, graph
            shutil.copyfile(graph, PAD4 / graph.name)
    payload = {"phase": "executable-configurations", "target": "mali-g57", "batches": {}}
    with (PAD4 / "matmul-alignment.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("batch", "matmul_slot", "dispatch", "m", "n", "k", "unaligned", "pipeline", "workgroup", "tile_sizes"))
        for batch, (config, graph) in sorted(names.items()):
            info = codegen(config)
            info["stablehlo_sha256"] = sha(graph)
            order = [n for n in dispatches if MATMUL.fullmatch(n)] if batch == 16 else info["command_order"]
            assert len(order) == 29 and set(order) == set(info["records"]), (batch, len(order), len(info["records"]))
            info["matmul_order"] = order
            payload["batches"][batch] = info
            for slot, name in enumerate(order, 1):
                r = info["records"][name]
                out.writerow((batch, slot, name, r["m"], r["n"], r["k"], " ".join(r["unaligned"]), r["pipeline"],
                              json.dumps(r["workgroup"]), json.dumps(r["tile_sizes"])))
    write_json(PAD4 / "codegen.json", payload)
    for name, dest in (("im2col-round2-same-algorithm.json", "im2col-round2-same-algorithm.json"), ("pad4.json", "pad4-results.json")):
        source = scratch / "final-trials" / name
        if source.exists():
            shutil.copyfile(source, PAD4 / dest)


def dump_other_batches(scratch, phone):
    timed = json.loads((scratch / "final-trials/pad4.json").read_text(encoding="utf-8"))["timed"]
    assert {row["batch"] for row in timed} == {2, 8, 16}
    libs = phone / "glibc/usr/lib/aarch64-linux-gnu"
    loader = libs / "ld-linux-aarch64.so.1"
    libpath = f"{libs}:{phone / 'python/lib'}"
    compiler = phone / "site-packages/iree/compiler/_mlir_libs/iree-compile"
    for row in timed:
        batch, steps = row["batch"], row["steps"]
        graph = scratch / f"final-trials/b{batch}-s{steps}-training.mlir"
        if batch == 16:
            assert graph.read_bytes() == (scratch / "profile.mlir").read_bytes()
            continue
        shutil.copyfile(graph, scratch / f"training-b{batch}.mlir")
        remote = phone / f"im2col-pad4/b{batch}-s{steps}-training.mlir"
        output = phone / f"im2col-pad4/config-b{batch}.mlir"
        command = ["env", f"MALI_GLIBC_LOADER={loader}", f"MALI_GLIBC_LIBRARIES={libpath}",
                   f"MALI_IREE_COMPILER={compiler}", f"IREE_LLVM_EMBEDDED_LINKER_PATH={phone / 'pjrt/iree-lld.sh'}",
                   f"TMPDIR={phone / 'tmp'}", str(loader), "--library-path", libpath, str(compiler), str(remote),
                   "--iree-input-type=stablehlo", "--iree-hal-target-device=vulkan", "--iree-vulkan-target=mali-g57",
                   "--compile-to=executable-configurations", "-o", str(output)]
        subprocess.run(["adb", "shell", "-T", shlex.join(command)], check=True, timeout=120)
        subprocess.run(["adb", "pull", str(output), str(scratch / f"config-b{batch}.mlir")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--phone-dir", type=PurePosixPath, help="Dump configurations for the completed batch 2 and 8 runs")
    args = parser.parse_args()
    if args.phone_dir:
        dump_other_batches(args.scratch, args.phone_dir)
    archive(args.scratch)
