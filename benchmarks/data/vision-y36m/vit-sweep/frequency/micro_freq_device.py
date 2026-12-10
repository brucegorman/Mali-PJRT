"""Alternate N=400 1 KiB chain off vs whole modes on the phone with HWCPipe GPU_ACTIVE bracketing."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def snapshot():
    text = subprocess.check_output(["/system/bin/dumpsys", "thermalservice"], text=True)
    current = text.partition("Current temperatures from HAL:")[2]
    temperatures = {
        key: float(value)
        for value, key in re.findall(r"mValue=([-\d.]+), mType=\d+, mName=(CPU|GPU),", current)
    }
    return {
        "clock_boottime_ns": time.clock_gettime_ns(time.CLOCK_BOOTTIME),
        "thermal_celsius": temperatures,
        "status": int(re.search(r"Thermal Status:\s*(\d+)", text)[1]),
    }


def consume(worker, marker):
    lines = []
    for line in worker.stdout:
        line = line.strip()
        if line.startswith(("MALI_TIMESTAMPS_ERROR", "MALI_BRACKET_COUNT_ERROR")) and not (
            marker == "CHAIN_READY" and line == "MALI_BRACKET_COUNT_ERROR 1 0"
        ):
            raise RuntimeError(line)
        lines.append(line)
        if line.startswith(marker):
            return lines
    raise RuntimeError(lines[-20:])


def wait_line(proc, prefix):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Sampler exited unexpectedly while waiting for {prefix}")
        line = line.strip()
        if line.startswith(prefix):
            return line


def parse_step(lines, mode):
    wall_ns = None
    gpu_ns = []
    boundaries = []
    for line in lines:
        if line.startswith("MALI_BOUNDARY "):
            _, role, tick, mask, period = line.split()
            boundaries.append([int(role), int(tick), int(mask), float(period)])
        elif line.startswith("MALI_WHOLE "):
            gpu_ns.append(int(line.split()[1]))
        elif line.startswith("RESNET_END "):
            wall_ns = int(line.split()[2])
    if boundaries:
        first, last = sorted(boundaries)
        assert first[0] == 1 and last[0] == 2 and first[2:] == last[2:]
        gpu_ns.append(round(((last[1] - first[1]) & first[2]) * first[3]))
    if mode == "whole":
        assert len(gpu_ns) == 1
    return {"wall_ns": wall_ns, "gpu_ns": gpu_ns}


def main():
    phone = Path(sys.argv[1])
    n = int(sys.argv[2])
    repeats = int(sys.argv[3])
    interval_ms = int(sys.argv[4])
    counters_out = sys.argv[5]
    sampler_bin = str(phone / "vit-frequency/gpu_freq_sampler")

    modes = ("off", "whole")
    with ExitStack() as stack:
        sampler = stack.enter_context(
            subprocess.Popen(
                [sampler_bin, "--interval-ms", str(interval_ms), "--ack", "--out", counters_out],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        )
        wait_line(sampler, "READY")

        workers = {}
        for mode in modes:
            extra = {"MALI_VULKAN_TIMESTAMPS": mode, "MALI_WHOLE_COMMAND_BUFFERS": "1"} if mode != "off" else {}
            env = {
                **os.environ,
                **extra,
                "MALI_IREE_TUNING_SPEC": "",
                "AUDIT_FLOW_FILE": str(phone / f"vit-followup/chain-256-{n}-from-flow.mlir"),
                "AUDIT_COMPILER_SHIM": str(phone / "compiler-shim"),
                "RESNET_REWRITE_SCRIPT": str(phone / "chain_flow.py"),
            }
            command = [
                "sh",
                str(phone / "followup-pjrt/run_on_phone.sh"),
                "--python",
                str(phone / "device_followup.py"),
                "chain",
                str(n),
                "256",
                str(phone / f"vit-followup/freq-interleave-{mode}.mlir"),
                "--samples",
                str(repeats),
                "--interactive",
            ]
            worker = stack.enter_context(
                subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            )
            workers[mode] = worker

        for worker in workers.values():
            consume(worker, "CHAIN_READY")

        for index in range(repeats):
            order = ("off", "whole") if index % 2 == 0 else ("whole", "off")
            for mode in order:
                worker = workers[mode]
                before = snapshot()
                tag = f"r{index + 1}_{mode}"
                sampler.stdin.write(f"MARK {tag}_begin\n")
                sampler.stdin.flush()
                wait_line(sampler, f"ACK {tag}_begin")

                start_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
                worker.stdin.write("go\n")
                worker.stdin.flush()
                lines = consume(worker, "RESNET_END ")
                end_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)

                sampler.stdin.write(f"MARK {tag}_end\n")
                sampler.stdin.flush()
                wait_line(sampler, f"ACK {tag}_end")
                after = snapshot()

                parsed = parse_step(lines, mode)
                sample = {
                    "n": n,
                    "mode": mode,
                    "round": index + 1,
                    "tag": tag,
                    "before": before,
                    "after": after,
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    **parsed,
                }
                print("CHAIN_SAMPLE " + json.dumps(sample), flush=True)

        sampler.stdin.write("QUIT\n")
        sampler.stdin.flush()
        wait_line(sampler, "ACK quit")
        rc = sampler.wait(timeout=10)
        if rc != 0:
            raise RuntimeError(f"Sampler exited with code {rc}")


if __name__ == "__main__":
    main()
