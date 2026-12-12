"""Unified Campaign C vision trial runner (tiny-vit, resnet-8) with optional HWCPipe sampling."""

import argparse
import hashlib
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

PHONE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHONE_ROOT))

from prepare_cifar10 import CIFAR10_SHA256
from vision_memory_probe import process_memory
from vision_models import MODELS, parameters, predict


class BgCpuMonitor:
    def __init__(self, pids, interval_s=1.0):
        self.pids = sorted({int(p) for p in pids if p})
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.raw = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _read_sample(pids):
        mono = time.monotonic()
        with open("/proc/stat", "r", encoding="utf-8") as f:
            cpu_line = f.readline()
        nums = [int(x) for x in cpu_line.split()[1:9]]
        sys_total = sum(nums)
        sys_busy = sys_total - (nums[3] + nums[4])  # exclude idle + iowait
        proc_ticks = {}
        for pid in pids:
            try:
                text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
                rp = text.rfind(")")
                fields = text[rp + 2 :].split()
                proc_ticks[pid] = int(fields[11]) + int(fields[12])
            except OSError:
                proc_ticks[pid] = None
        return mono, sys_total, sys_busy, proc_ticks

    def _run(self):
        while not self.stop_event.wait(self.interval_s):
            self.raw.append(self._read_sample(self.pids))

    def start(self):
        self.raw.append(self._read_sample(self.pids))
        self.thread.start()

    def stop_and_summarize(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.raw.append(self._read_sample(self.pids))
        series = []
        tot_sys = 0
        tot_sys_busy = 0
        tot_own = 0
        for (t0, st0, sb0, p0), (t1, st1, sb1, p1) in zip(self.raw[:-1], self.raw[1:]):
            dt_tot = st1 - st0
            if dt_tot <= 0:
                continue
            dt_busy = sb1 - sb0
            d_own = sum(max(0, p1[pid] - p0[pid]) for pid in self.pids if p0[pid] is not None and p1[pid] is not None)
            d_bg_raw = dt_busy - d_own
            d_bg = max(0, d_bg_raw)
            tot_sys += dt_tot
            tot_sys_busy += dt_busy
            tot_own += d_own
            series.append({
                "dt_s": t1 - t0,
                "d_sys_total": dt_tot,
                "d_sys_busy": dt_busy,
                "d_own": d_own,
                "d_bg_raw": d_bg_raw,
                "sys_cpu_pct": 100.0 * dt_busy / dt_tot,
                "own_cpu_pct": 100.0 * d_own / dt_tot,
                "bg_cpu_pct": 100.0 * d_bg / dt_tot,
            })
        ge250 = [x["bg_cpu_pct"] for x in series if x["dt_s"] >= 0.25]
        return {
            "sample_count": len(self.raw),
            "interval_count": len(series),
            "pids_subtracted": self.pids,
            "sys_cpu_mean_pct": (100.0 * tot_sys_busy / tot_sys) if tot_sys else 0.0,
            "own_cpu_mean_pct": (100.0 * tot_own / tot_sys) if tot_sys else 0.0,
            "bg_cpu_mean_pct": (100.0 * max(0, tot_sys_busy - tot_own) / tot_sys) if tot_sys else 0.0,
            "bg_cpu_raw_mean_pct": (100.0 * (tot_sys_busy - tot_own) / tot_sys) if tot_sys else 0.0,
            "bg_cpu_max_pct_ge250ms": max(ge250) if ge250 else None,
            "bg_cpu_max_pct_all": max((x["bg_cpu_pct"] for x in series), default=None),
            "series": series,
        }


def wait_line(proc, prefix):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Sampler exited unexpectedly while waiting for {prefix}")
        line = line.strip()
        if line.startswith(prefix):
            return line


def checkpoint_data(directory, split, indices):
    images = np.load(directory / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(directory / f"{split}_labels.npy", mmap_mode="r")
    return images[indices], labels[indices].astype(np.int32)


def losses(logits, labels):
    return -jnp.sum(jax.nn.log_softmax(logits) * jax.nn.one_hot(labels, 10), axis=-1)


def compile_function(function, *operands, stablehlo=None, conv_free=False):
    start = time.perf_counter()
    lowered = jax.jit(function).lower(*operands)
    lower_s = time.perf_counter() - start
    if stablehlo is not None or conv_free:
        text = lowered.as_text()
        if conv_free and "stablehlo.convolution" in text:
            raise RuntimeError("The im2col graph contains a StableHLO convolution")
        if stablehlo is not None:
            stablehlo.write_text(text, encoding="utf-8")
    start = time.perf_counter()
    compiled = lowered.compile()
    return compiled, {"trace_and_lower_s": lower_s, "compile_and_load_s": time.perf_counter() - start}


def memory():
    return {
        "python_bytes": process_memory(os.getpid()),
        "worker_bytes": process_memory(os.environ.get("MALI_WORKER_PID")),
    }


def run(args):
    metadata = json.loads((args.data / "source.json").read_text(encoding="utf-8"))
    if metadata["archive_sha256"] != CIFAR10_SHA256:
        raise ValueError("Unexpected prepared CIFAR-10 archive fingerprint")
    if args.steps * args.batch > metadata["train"] or args.eval_examples > metadata["test"]:
        raise ValueError("The fixed budget exceeds the available train or test split")

    jax.config.update("jax_platforms", args.platform)
    jax.config.update("jax_enable_compilation_cache", False)
    device, = jax.devices(args.platform)
    dtype = jnp.float32 if args.precision == "fp32" else jnp.float16
    if args.split_standard == "auto":
        split_standard = args.platform == "mali" and args.model != "tiny-vit" and not args.resnet_im2col
    elif args.split_standard == "true":
        split_standard = True
    else:
        split_standard = False

    initial = parameters(args.model, args.seed, resnet_pad_stem=args.resnet_pad_stem)
    offsets = np.cumsum([0, *(p.size for p in initial)]).tolist()
    flat = np.concatenate([p.ravel() for p in initial])
    state = jax.device_put((flat, np.zeros_like(flat)), device)

    training_indices = np.random.default_rng(args.seed + 1).permutation(metadata["train"])
    training_indices = training_indices[: args.steps * args.batch].reshape(args.steps, args.batch)
    images, labels = checkpoint_data(args.data, "train", training_indices)
    batches = [jax.device_put((x, y), device) for x, y in zip(images, labels, strict=True)]
    del images, labels
    jax.block_until_ready((state, batches))

    def forward(p, x):
        weights = tuple(
            p[start:stop].reshape(w.shape)
            for w, start, stop in zip(initial, offsets[:-1], offsets[1:], strict=True)
        )
        return predict(
            args.model,
            weights,
            x,
            dtype,
            split_standard,
            im2col=args.resnet_im2col,
            vit_pack_dx=args.vit_pack_dx,
        )

    def step(current, x, y):
        p, momentum = current
        value, gradient = jax.value_and_grad(lambda w: losses(forward(w, x), y).mean())(p)
        momentum = 0.9 * momentum + gradient
        return (p - args.learning_rate * momentum, momentum), value

    print(f"Compiling {args.model} {args.platform} {args.precision} batch={args.batch} split={split_standard}", flush=True)
    train, train_compile = compile_function(
        step, state, *batches[0], stablehlo=args.stablehlo, conv_free=args.resnet_im2col
    )
    print(f"Training compilation: {json.dumps(train_compile)}", flush=True)

    sampler = None
    if args.sampler:
        sampler = subprocess.Popen(
            [args.sampler, "--interval-ms", str(args.interval_ms), "--ack", "--out", str(args.counters_out)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    try:
        if sampler:
            wait_line(sampler, "READY")
            sampler.stdin.write("MARK warmup_start\n")
            sampler.stdin.flush()
            wait_line(sampler, "ACK warmup_start")

        jax.block_until_ready(train(state, *batches[0]))

        if sampler:
            sampler.stdin.write("MARK train_start\n")
            sampler.stdin.flush()
            wait_line(sampler, "ACK train_start")

        bg_monitor = None
        if args.bg_monitor:
            own_pids = [os.getpid(), os.environ.get("MALI_WORKER_PID"), sampler.pid if sampler else None]
            bg_monitor = BgCpuMonitor(own_pids, interval_s=args.bg_interval_s)
            bg_monitor.start()

        trajectory = []
        boot_start_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        start = time.perf_counter()
        for index, (x, y) in enumerate(batches, 1):
            if args.profile_dispatches:
                print(f"RESNET_BEGIN {index}", flush=True)
                step_start = time.perf_counter_ns()
            state, loss = jax.block_until_ready(train(state, x, y))
            if args.profile_dispatches:
                print(f"RESNET_END {index} {time.perf_counter_ns() - step_start}", flush=True)
            trajectory.append(loss)
        train_s = time.perf_counter() - start
        boot_end_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)

        bg_during = bg_monitor.stop_and_summarize() if bg_monitor else None

        if sampler:
            sampler.stdin.write("MARK train_end\n")
            sampler.stdin.flush()
            wait_line(sampler, "ACK train_end")
            sampler.stdin.write("QUIT\n")
            sampler.stdin.flush()
            wait_line(sampler, "ACK quit")
            rc = sampler.wait(timeout=10)
            if rc != 0:
                raise RuntimeError(f"Sampler exited with code {rc}")
    finally:
        if sampler and sampler.poll() is None:
            sampler.kill()

    train_memory = memory()
    if any(array.device != device or array.dtype != jnp.float32 for array in state):
        raise RuntimeError(f"Expected FP32 parameters and momentum on {device}")
    print(f"Training completed in {train_s:.3f} s", flush=True)

    eval_indices = np.random.default_rng(args.seed + 2).permutation(metadata["test"])[: args.eval_examples]
    images, labels = checkpoint_data(args.data, "test", eval_indices.reshape(-1, args.eval_batch))

    def evaluate(p, x, y):
        logits = forward(p, x)
        return jnp.sum(losses(logits, y)), jnp.sum(jnp.argmax(logits, axis=-1) == y)

    first_eval_batch = jax.device_put((images[0], labels[0]), device)
    evaluate, eval_compile = compile_function(evaluate, state[0], *first_eval_batch)
    total_loss = 0.0
    total_correct = 0
    for x, y in zip(images, labels, strict=True):
        loss, correct = jax.device_get(evaluate(state[0], *jax.device_put((x, y), device)))
        total_loss += float(loss)
        total_correct += int(correct)

    weights, loss_values = jax.device_get((state[0], trajectory))
    if not np.isfinite(weights).all() or not np.isfinite(loss_values).all() or not np.isfinite(total_loss):
        raise RuntimeError("The run produced non-finite training or validation values")
    np.save(args.checkpoint, weights, allow_pickle=False)
    standard_conv = (
        ("im2col-pad4" if args.resnet_pad_stem else "im2col")
        if args.resnet_im2col
        else (("output-channel-split" if split_standard else "native") if args.model != "tiny-vit" else None)
    )
    result = {
        "jax_version": jax.__version__,
        "device": device.device_kind,
        "model": args.model,
        "platform": args.platform,
        "precision": args.precision,
        "batch": args.batch,
        "steps": args.steps,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "parameters": int(weights.size),
        "standard_conv": standard_conv,
        "vit_pack_dx": args.vit_pack_dx,
        "sched_getaffinity": sorted(os.sched_getaffinity(0)),
        "sampler_enabled": bool(args.sampler),
        "bg_monitor_enabled": bool(args.bg_monitor),
        "bg_during": bg_during,
        "training_indices_sha256": hashlib.sha256(training_indices.astype("<i4").tobytes()).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(eval_indices.astype("<i4").tobytes()).hexdigest(),
        "training_compile": train_compile,
        "evaluation_compile": eval_compile,
        "train_s": train_s,
        "train_boot_start_s": boot_start_ns * 1e-9,
        "train_boot_end_s": boot_end_ns * 1e-9,
        "examples_per_s": args.steps * args.batch / train_s,
        "training_loss": [float(value) for value in loss_values],
        "validation": {
            "examples": args.eval_examples,
            "loss": total_loss / args.eval_examples,
            "correct": total_correct,
            "accuracy": total_correct / args.eval_examples,
        },
        "at_training_end": train_memory,
        "at_evaluation_end": memory(),
    }
    print("VISION_RESULT " + json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--platform", choices=("cpu", "mali"), required=True)
    parser.add_argument("--precision", choices=("fp32", "mixed"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--eval-examples", type=int, default=128)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--resnet-im2col", action="store_true")
    parser.add_argument("--resnet-pad-stem", action="store_true")
    parser.add_argument("--split-standard", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--vit-pack-dx", action="store_true")
    parser.add_argument("--stablehlo", type=Path)
    parser.add_argument("--profile-dispatches", action="store_true")
    parser.add_argument("--sampler")
    parser.add_argument("--counters-out", type=Path)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--bg-monitor", action="store_true")
    parser.add_argument("--bg-interval-s", type=float, default=1.0)
    args = parser.parse_args()
    if bool(args.sampler) != bool(args.counters_out):
        parser.error("--sampler and --counters-out must be provided together")
    run(args)


if __name__ == "__main__":
    main()
