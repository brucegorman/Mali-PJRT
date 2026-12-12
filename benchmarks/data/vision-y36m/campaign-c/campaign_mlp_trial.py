"""Unified Campaign C MLP ranker trial runner with optional HWCPipe sampling."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

PHONE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHONE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign_vision_trial import BgCpuMonitor
from valhall_ranker import (
    INPUT_SIZE,
    evaluate,
    initialize_params,
    make_examples,
    numpy_predict,
    train_epoch,
)


def wait_line(proc, prefix):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Sampler exited unexpectedly while waiting for {prefix}")
        line = line.strip()
        if line.startswith(prefix):
            return line


def run(args):
    jax.config.update("jax_platforms", args.platform)
    jax.config.update("jax_enable_compilation_cache", False)
    device, = jax.devices(args.platform)

    rng = np.random.default_rng(42)
    train_features, train_labels = make_examples(rng, 1024)
    eval_features, eval_labels = make_examples(rng, 64)
    width = 1024
    blocks = args.blocks
    batch_size = 4096
    pairs_per_block = train_labels.size
    updates_per_block = pairs_per_block // batch_size
    input_size = INPUT_SIZE
    permutation = rng.permutation(pairs_per_block)
    batches = train_features.reshape(-1, input_size)[permutation].reshape(-1, batch_size, input_size)
    labels = train_labels.ravel()[permutation].reshape(-1, batch_size)
    layer_sizes = (input_size, width, width, 1)
    initial = initialize_params(np.random.default_rng(17), layer_sizes)
    initial_loss, _, _ = evaluate(numpy_predict(initial, eval_features), eval_labels)
    initial_state, batches, labels = jax.device_put(
        ((initial, jax.tree.map(np.zeros_like, initial)), batches, labels),
        device,
    )
    jax.block_until_ready((initial_state, batches, labels))

    learning_rate = 0.04 * min(1, 256 / width)
    train_jit = jax.jit(train_epoch, static_argnames=("learning_rate", "mixed_precision", "pack_input_gradient"))
    start = time.perf_counter()
    train = train_jit.lower(
        initial_state,
        batches,
        labels,
        learning_rate=learning_rate,
        mixed_precision=args.case in ("mixed", "mixed-packed"),
        pack_input_gradient=args.case == "mixed-packed",
    ).compile()
    compile_seconds = time.perf_counter() - start
    parameter_count = sum(param.size for param in jax.tree.leaves(initial))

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

        jax.block_until_ready(train(initial_state, batches, labels))

        if sampler:
            sampler.stdin.write("MARK train_start\n")
            sampler.stdin.flush()
            wait_line(sampler, "ACK train_start")

        bg_monitor = None
        if args.bg_monitor:
            own_pids = [os.getpid(), os.environ.get("MALI_WORKER_PID"), sampler.pid if sampler else None]
            bg_monitor = BgCpuMonitor(own_pids, interval_s=args.bg_interval_s)
            bg_monitor.start()

        durations = []
        state = initial_state
        boot_start_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        total_start = time.perf_counter()
        for _ in range(1, blocks + 1):
            b0 = time.perf_counter()
            state = train(state, batches, labels)
            jax.block_until_ready(state)
            durations.append(time.perf_counter() - b0)
        total_seconds = time.perf_counter() - total_start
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

    if any(leaf.device != device or leaf.dtype != jnp.float32 for leaf in jax.tree.leaves(state)):
        raise RuntimeError(f"Expected FP32 optimizer state on {device}")
    final_loss, accuracy, ndcg = evaluate(numpy_predict(state[0], eval_features), eval_labels)
    if not (np.isfinite(final_loss) and final_loss < initial_loss):
        raise RuntimeError("Sustained training did not improve the held-out loss")

    flat_weights = np.concatenate([np.asarray(leaf, dtype=np.float32).ravel() for leaf in jax.tree.leaves(state[0])])
    if args.checkpoint:
        np.save(args.checkpoint, flat_weights, allow_pickle=False)

    result = {
        "jax_version": jax.__version__,
        "device": device.device_kind,
        "model": "mlp-ranker",
        "platform": args.platform,
        "case": args.case,
        "tuning_spec": os.environ.get("MALI_IREE_TUNING_SPEC", ""),
        "batch": batch_size,
        "blocks": blocks,
        "updates": blocks * updates_per_block,
        "pairs": blocks * pairs_per_block,
        "parameters": int(parameter_count),
        "sched_getaffinity": sorted(os.sched_getaffinity(0)),
        "sampler_enabled": bool(args.sampler),
        "bg_monitor_enabled": bool(args.bg_monitor),
        "bg_during": bg_during,
        "compile_and_load_s": compile_seconds,
        "block_s": durations,
        "total_train_s": total_seconds,
        "sum_block_s": sum(durations),
        "pairs_per_s": blocks * pairs_per_block / total_seconds,
        "updates_per_s": (blocks * updates_per_block) / total_seconds,
        "train_boot_start_s": boot_start_ns * 1e-9,
        "train_boot_end_s": boot_end_ns * 1e-9,
        "eval_loss_before": float(initial_loss),
        "eval_loss_after": float(final_loss),
        "accuracy": float(accuracy),
        "ndcg_at_5": float(ndcg),
    }
    print("MLP_RESULT " + json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("cpu", "mali"), required=True)
    parser.add_argument("--case", choices=("fp32", "mixed", "mixed-packed"), required=True)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--checkpoint", type=Path)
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
