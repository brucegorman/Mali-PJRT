"""Run paired Vulkan timestamp diagnostics on the phone and preserve raw samples."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import compile_phase
from sweep import adb, shell, thermal, wait_cool, write_json
from chain_flow import graph as flow_graph

LENGTHS = (1, 10, 50, 100, 200, 400)
SIZES = (256, 262144)


def launch(args, label, program, parameters, mode="off", *, labels=False, cooldown=20, buffers=1, flow=None, worker=True):
    condition = wait_cool(cooldown, 38)
    phone = args.phone_dir
    flags = ["MALI_IREE_TUNING_SPEC="]
    if mode != "off":
        flags += [f"MALI_VULKAN_TIMESTAMPS={mode}"]
    if mode == "whole":
        flags += [f"MALI_WHOLE_COMMAND_BUFFERS={buffers}"]
    if labels:
        flags += ["MALI_KERNEL_LABELS=1"]
    if flow is not None:
        flags += [f"AUDIT_FLOW_FILE={flow}", f"AUDIT_COMPILER_SHIM={phone / 'compiler-shim'}",
                  f"RESNET_REWRITE_SCRIPT={phone / 'chain_flow.py'}"]
    command = ["env", *flags, "sh", phone / "followup-pjrt/run_on_phone.sh", "--python" if worker else "--script", phone / program, *parameters]
    file = args.scratch / f"{label}.log"
    power = shell("dumpsys", "battery").splitlines()
    print(f"Run {label}", flush=True)
    with file.open("w", encoding="utf-8") as out:
        result = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, command))], stdout=out,
                                stderr=subprocess.STDOUT, timeout=1200)
    metadata = {"thermal_before": condition, "thermal_after": thermal(), "battery_before": power,
                "exit_code": result.returncode}
    return metadata, file.read_text(encoding="utf-8", errors="replace")


def step_samples(text, mode):
    samples = []
    current = None
    for line in text.splitlines():
        if line.startswith("RESNET_BEGIN "):
            assert current is None
            current = {"step": int(line.split()[1]), "gpu_ns": [], "dispatches": [], "boundaries": []}
        elif current is not None:
            if line.startswith(("MALI_TIMESTAMPS_ERROR", "MALI_BRACKET_COUNT_ERROR")):
                raise ValueError(line)
            if line.startswith("MALI_BOUNDARY "):
                _, role, tick, mask, period = line.split()
                current["boundaries"].append([int(role), int(tick), int(mask), float(period)])
            if line.startswith("MALI_WHOLE "):
                current["gpu_ns"].append(int(line.split()[1]))
            if line.startswith("MALI_TIMESTAMPS "):
                current["dispatches"].append(list(map(int, line.split()[1:])))
            if line.startswith("MALI_QUEUE_PHASES "):
                current.setdefault("queue_phase_ns", []).append(list(map(int, line.split()[1:])))
            if line.startswith("RESNET_END "):
                _, index, ns = line.split()
                assert current["step"] == int(index)
                if current["boundaries"]:
                    first, last = sorted(current["boundaries"])
                    assert first[0] == 1 and last[0] == 2 and first[2:] == last[2:]
                    current["gpu_ns"].append(round(((last[1] - first[1]) & first[2]) * first[3]))
                current["wall_ns"] = int(ns)
                samples.append(current)
                current = None
    assert current is None and samples, text[-1300:]
    if mode == "whole":
        assert all(len(r["gpu_ns"]) == 1 for r in samples)
    if mode == "detail":
        assert all(r["dispatches"] for r in samples)
    return samples


def micro(args):
    path = HERE / "micro-bracket.json"
    data = json.loads(path.read_text()) if path.exists() else {
        "diagnostic_worker": shell("sha256sum", args.phone_dir / "followup-pjrt/mali_worker").strip(),
        "phone_fingerprint": shell("getprop", "ro.build.fingerprint").strip(),
        "warmups": 3, "rows": [], "verification": {}, "mode_notes": {
            "off": "No timestamp queries", "whole": "One pair across the first and last command buffer of the invocation",
            "detail": "Pairs for each dispatch and copy, one summary line per command buffer",
            "detail-log": "As in detail, with legacy stderr lines for each dispatch",
        }}
    complete = {(r["elements"], r["requested"], r["mode"]) for r in data["rows"]}
    for elements in SIZES:
        for index, n in enumerate(LENGTHS):
            if args.pilot and n != 10:
                continue
            graph = args.phone_dir / "vit-followup" / f"chain-{elements}-{n}.mlir"
            key = f"{elements}-{n}"
            flow = args.scratch / f"chain-{key}-from-flow.mlir"
            flow.write_text(flow_graph((HERE / "chain-template.mlir").read_text(encoding="utf-8"), n, elements), encoding="utf-8")
            remote_flow = args.phone_dir / "vit-followup" / flow.name
            adb("push", flow, remote_flow)
            if key not in data["verification"]:
                executable = compile_phase(args, flow, "executable-configurations", from_flow=True)
                ir = executable.read_text(encoding="utf-8")
                commands = [line.strip() for line in ir.splitlines() if "stream.cmd.dispatch " in line]
                assert len(commands) == n, (n, len(commands), commands[:5])
                data["verification"][key] = {
                    "compiled_dispatch_count": len(commands), "commands": commands,
                    "flow_sha256": hashlib.sha256(flow.read_bytes()).hexdigest(),
                    "config_sha256": hashlib.sha256(executable.read_bytes()).hexdigest()}
            modes = ("off", "whole", "detail")
            order = ("whole",) if args.pilot else modes[index % 3:] + modes[:index % 3]
            if not args.pilot and n == 200 and elements == 256:
                order += ("detail-log",)
            for mode in order:
                if (elements, n, mode) in complete:
                    continue
                actual_mode = "detail" if mode == "detail-log" else mode
                metadata, text = launch(args, f"chain-{elements}-{n}-{mode}", "device_followup.py",
                                        ["chain", n, elements, graph, "--samples", 21], actual_mode,
                                        labels=mode == "detail-log", cooldown=2, buffers=1, flow=remote_flow)
                if metadata["exit_code"]:
                    raise RuntimeError(text[-2000:])
                samples = step_samples(text, actual_mode)
                if actual_mode == "detail":
                    assert all(sum(cb[0] for cb in r["dispatches"]) == n for r in samples)
                data["rows"].append({"elements": elements, "requested": n, "mode": mode,
                                     "samples": samples, **metadata})
                write_json(path, data)
            if args.pilot:
                return


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--phone-dir", type=PurePosixPath, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--phase-audit", action="store_true")
    args = p.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    return args


if __name__ == "__main__":
    micro(cli())
