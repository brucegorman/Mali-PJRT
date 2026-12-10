"""Run one formal Tiny ViT trial on the phone while sampling GPU_ACTIVE via HWCPipe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np

from prepare_cifar10 import CIFAR10_SHA256
from vision_memory_probe import process_memory
from vision_models import parameters, predict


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


def compile_function(function, *operands):
    start = time.perf_counter()
    lowered = jax.jit(function).lower(*operands)
    lower_s = time.perf_counter() - start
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

    jax.config.update("jax_platforms", "mali")
    jax.config.update("jax_enable_compilation_cache", False)
    device, = jax.devices("mali")
    dtype = jnp.float16
    initial = parameters("tiny-vit", args.seed, resnet_pad_stem=False)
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
        return predict("tiny-vit", weights, x, dtype, False, im2col=False, vit_pack_dx=False)

    def step(current, x, y):
        p, momentum = current
        value, gradient = jax.value_and_grad(lambda w: losses(forward(w, x), y).mean())(p)
        momentum = 0.9 * momentum + gradient
        return (p - args.learning_rate * momentum, momentum), value

    print(f"Compiling tiny-vit mali mixed batch={args.batch}", flush=True)
    train, train_compile = compile_function(step, state, *batches[0])
    print(f"Training compilation: {json.dumps(train_compile)}", flush=True)

    sampler = subprocess.Popen(
        [args.sampler, "--interval-ms", str(args.interval_ms), "--ack", "--out", str(args.counters_out)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        wait_line(sampler, "READY")
        sampler.stdin.write("MARK warmup_start\n")
        sampler.stdin.flush()
        wait_line(sampler, "ACK warmup_start")

        jax.block_until_ready(train(state, *batches[0]))

        sampler.stdin.write("MARK train_start\n")
        sampler.stdin.flush()
        wait_line(sampler, "ACK train_start")

        trajectory = []
        boot_start_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        start = time.perf_counter()
        for x, y in batches:
            state, loss = jax.block_until_ready(train(state, x, y))
            trajectory.append(loss)
        train_s = time.perf_counter() - start
        boot_end_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)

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
        if sampler.poll() is None:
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
    result = {
        "jax_version": jax.__version__,
        "device": device.device_kind,
        "model": "tiny-vit",
        "platform": "mali",
        "precision": "mixed",
        "batch": args.batch,
        "steps": args.steps,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "parameters": int(weights.size),
        "vit_pack_dx": False,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--sampler", required=True)
    parser.add_argument("--counters-out", type=Path, required=True)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--eval-examples", type=int, default=128)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
