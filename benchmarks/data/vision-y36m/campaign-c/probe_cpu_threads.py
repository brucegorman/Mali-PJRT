"""Inspect JAX 0.6.1 CPU threading and XLA flags during Tiny ViT CPU training on Android."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/data/local/tmp/jax-mali-vision-run.6d4iIJ")
from prepare_cifar10 import CIFAR10_SHA256
from vision_models import parameters, predict


def sample_proc_tasks(pid):
    tasks = []
    task_dir = Path(f"/proc/{pid}/task")
    for tid_dir in task_dir.iterdir():
        tid = tid_dir.name
        try:
            comm = (tid_dir / "comm").read_text(encoding="utf-8", errors="replace").strip()
            stat_text = (tid_dir / "stat").read_text(encoding="utf-8", errors="replace").strip()
            rparen = stat_text.rfind(")")
            fields = stat_text[rparen + 2 :].split()
            state = fields[0]
            psr = int(fields[36])  # field 39 total: pid(1), comm(2), state(3)->fields[0], ..., processor(39)->fields[36]
            utime = int(fields[11])
            stime = int(fields[12])
            cpus_allowed = ""
            for line in (tid_dir / "status").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("Cpus_allowed_list:"):
                    cpus_allowed = line.split(":", 1)[1].strip()
                    break
            tasks.append({"tid": int(tid), "comm": comm, "state": state, "psr": psr,
                          "utime": utime, "stime": stime, "cpus_allowed": cpus_allowed})
        except OSError:
            pass
    return tasks


def main():
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_compilation_cache", False)
    device, = jax.devices("cpu")

    data_dir = Path("/data/local/tmp/jax-mali-vision-run.6d4iIJ/cifar10")
    images = np.load(data_dir / "train_images.npy", mmap_mode="r")
    labels = np.load(data_dir / "train_labels.npy", mmap_mode="r")
    x = jax.device_put(np.asarray(images[:16]), device)
    y = jax.device_put(np.asarray(labels[:16], dtype=np.int32), device)

    initial = parameters("tiny-vit", 47)
    offsets = np.cumsum([0, *(p.size for p in initial)]).tolist()
    flat = np.concatenate([p.ravel() for p in initial])
    state = jax.device_put((flat, np.zeros_like(flat)), device)

    def forward(p, img):
        weights = tuple(p[s:e].reshape(w.shape) for w, s, e in zip(initial, offsets[:-1], offsets[1:], strict=True))
        return predict("tiny-vit", weights, img, jnp.float32, False)

    def step(curr, img, lbl):
        p, mom = curr
        val, grad = jax.value_and_grad(lambda w: -jnp.sum(jax.nn.log_softmax(forward(w, img)) * jax.nn.one_hot(lbl, 10), axis=-1).mean())(p)
        mom = 0.9 * mom + grad
        return (p - 0.01 * mom, mom), val

    fn = jax.jit(step).lower(state, x, y).compile()
    jax.block_until_ready(fn(state, x, y))

    pid = os.getpid()
    main_tid = threading.get_native_id()
    monitor_tid = None
    stop = False
    snapshots = []

    def monitor():
        nonlocal monitor_tid
        monitor_tid = threading.get_native_id()
        while not stop:
            snapshots.append(sample_proc_tasks(pid))
            time.sleep(0.05)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    t0 = time.perf_counter()
    for _ in range(15):
        state, loss = jax.block_until_ready(fn(state, x, y))
    dt = time.perf_counter() - t0
    stop = True
    t.join()

    # Aggregate unique thread names/tids, cores observed, active user+sys ticks delta
    by_tid = {}
    for snap in snapshots:
        for row in snap:
            by_tid.setdefault(row["tid"], []).append(row)

    summary = []
    for tid, hist in sorted(by_tid.items()):
        ticks = (hist[-1]["utime"] + hist[-1]["stime"]) - (hist[0]["utime"] + hist[0]["stime"])
        cores = sorted({h["psr"] for h in hist})
        running_cores = sorted({h["psr"] for h in hist if h["state"] == "R"})
        summary.append({
            "tid": tid,
            "comm": hist[-1]["comm"],
            "cpus_allowed": hist[-1]["cpus_allowed"],
            "tick_delta": ticks,
            "cores_seen": cores,
            "running_cores": running_cores,
        })

    out = {
        "pid": pid,
        "main_tid": main_tid,
        "monitor_tid": monitor_tid,
        "sched_getaffinity": sorted(os.sched_getaffinity(0)),
        "env_XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
        "env_OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
        "train_s_15steps": dt,
        "img_per_s": 15 * 16 / dt,
        "snapshot_count": len(snapshots),
        "total_threads": len(by_tid),
        "active_threads_tick_delta_gt0": sum(1 for r in summary if r["tick_delta"] > 0),
        "threads": summary,
    }
    print("THREAD_PROBE " + json.dumps(out))


if __name__ == "__main__":
    main()
