"""Alternate the three measurement modes while their executables stay resident."""
from contextlib import ExitStack
import itertools
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

NODES = ("/sys/class/devfreq/13000000.mali/cur_freq",
         "/sys/class/misc/mali0/device/cur_freq",
         "/sys/kernel/ged/hal/current_freqency",
         "/proc/gpufreq/gpufreq_var_dump")


def snapshot():
    freq = {}
    for path in NODES:
        try:
            freq[path] = Path(path).read_text().strip()
        except OSError as exc:
            freq[path] = {"errno": exc.errno, "error": exc.strerror}
    text = subprocess.check_output(["/system/bin/dumpsys", "thermalservice"], text=True)
    current = text.partition("Current temperatures from HAL:")[2]
    temperatures = {key: float(value) for value, key in re.findall(r"mValue=([-\d.]+), mType=\d+, mName=(CPU|GPU),", current)}
    return {"clock_boottime_ns": time.clock_gettime_ns(time.CLOCK_BOOTTIME), "frequency_nodes": freq,
            "thermal_celsius": temperatures, "status": int(re.search(r"Thermal Status:\s*(\d+)", text)[1])}


def consume(worker, marker):
    lines = []
    for line in worker.stdout:
        line = line.strip()
        if line.startswith(("MALI_TIMESTAMPS_ERROR", "MALI_BRACKET_COUNT_ERROR")) and not (
                marker == "CHAIN_READY" and line == "MALI_BRACKET_COUNT_ERROR 1 0"):
            raise RuntimeError(line)
        lines.append(line)
        if line.startswith(marker):
            return lines
    raise RuntimeError(lines[-20:])


def measure():
    phone = Path(sys.argv[1])
    n, repeats = map(int, sys.argv[2:4])
    phases = len(sys.argv) > 4 and sys.argv[4] == "phases"
    modes = ("off", "whole", "detail")
    with ExitStack() as stack:
        workers = {}
        for mode in modes:
            extra = {"MALI_VULKAN_TIMESTAMPS": mode, "MALI_WHOLE_COMMAND_BUFFERS": "1"} if mode != "off" else {}
            if phases:
                extra["MALI_QUEUE_PHASES"] = "1"
            env = {**os.environ, **extra, "MALI_IREE_TUNING_SPEC": "",
                   "AUDIT_FLOW_FILE": str(phone / f"vit-followup/chain-256-{n}-from-flow.mlir"),
                   "AUDIT_COMPILER_SHIM": str(phone / "compiler-shim"),
                   "RESNET_REWRITE_SCRIPT": str(phone / "chain_flow.py")}
            package = "followup-queue-pjrt" if phases else "followup-pjrt"
            command = ["sh", phone / package / "run_on_phone.sh", "--python", phone / "device_followup.py",
                       "chain", str(n), "256", phone / f"vit-followup/interleave-{mode}.mlir",
                       "--samples", str(repeats), "--interactive"]
            worker = stack.enter_context(subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                          stderr=subprocess.STDOUT, text=True, bufsize=1))
            workers[mode] = worker
        for worker in workers.values():
            consume(worker, "CHAIN_READY")
        orders = tuple(itertools.permutations(modes))
        for index in range(repeats):
            for mode in orders[index % len(orders)]:
                worker = workers[mode]
                before = snapshot()
                start_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
                worker.stdin.write("go\n")
                worker.stdin.flush()
                lines = consume(worker, "RESNET_END ")
                end_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
                after = snapshot()
                print("CHAIN_SAMPLE " + json.dumps({"n": n, "mode": mode, "round": index+1, "before": before, "after": after,
                      "start_ns": start_ns, "end_ns": end_ns, "lines": lines}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[4] == "phases":
        measure()
        sys.exit()
    config = '''buffers { size_kb: 2048 fill_policy: RING_BUFFER }
data_sources { config { name: "linux.ftrace" ftrace_config { ftrace_events: "power/gpu_frequency" } } }
'''
    trace_path = f"/data/misc/perfetto-traces/jax-mali-frequency-{sys.argv[2]}.trace"
    with subprocess.Popen(["/system/bin/perfetto", "--txt", "-c", "-", "-o", trace_path], stdin=subprocess.PIPE, text=True) as trace:
        trace.stdin.write(config)
        trace.stdin.close()
        try:
            measure()
        finally:
            if trace.poll() is None:
                trace.send_signal(signal.SIGINT)
