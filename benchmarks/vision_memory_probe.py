"""Compare Android and IREE memory accounting during a short Mali MLP run."""

import json
import os
from pathlib import Path
import subprocess

import jax
import numpy as np


def process_memory(pid):
    if pid is None:
        return None
    values = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmHWM", "VmRSS"):
            values[name] = int(value.split()[0]) * 1024
    return values


def snapshot(worker):
    meminfo = subprocess.run(["/system/bin/dumpsys", "meminfo", worker],
                             capture_output=True, text=True, check=True)
    rows = [line.strip() for line in meminfo.stdout.splitlines()
            if any(marker in line for marker in ("Graphics:", "GL mtrack", "TOTAL PSS:"))]
    return {"worker_status_bytes": process_memory(worker), "python_status_bytes": process_memory(os.getpid()),
            "dumpsys_kib": rows}


def main():
    device, = jax.devices("mali")
    worker = os.environ["MALI_WORKER_PID"]
    before = snapshot(worker)
    rng = np.random.default_rng(2)
    initial = tuple(rng.standard_normal(s, dtype=np.float32) * 0.02
                    for s in ((32, 1024), (1024, 1024), (1024, 1)))
    x = rng.standard_normal((2048, 32), dtype=np.float32)
    target = rng.standard_normal((2048, 1), dtype=np.float32)
    params, x, target = jax.device_put((initial, x, target), device)

    @jax.jit
    def step(params, x, target):
        def loss(p):
            return ((jax.nn.relu(jax.nn.relu(x @ p[0]) @ p[1]) @ p[2] - target) ** 2).mean()

        value, grads = jax.value_and_grad(loss)(params)
        return value, jax.tree.map(lambda p, g: p - 0.01 * g, params, grads)

    for _ in range(3):
        loss, params = jax.block_until_ready(step(params, x, target))
    print(json.dumps({"device": device.device_kind, "loss": float(loss),
                      "before": before, "after": snapshot(worker)}), flush=True)


if __name__ == "__main__":
    main()
