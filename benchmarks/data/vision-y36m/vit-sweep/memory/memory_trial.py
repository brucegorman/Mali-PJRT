"""Run one 24-step Tiny ViT trial with high-rate /proc/<pid>/smaps and dumpsys meminfo sampling."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_cifar10 import CIFAR10_SHA256
from vision_memory_probe import process_memory
from vision_models import parameters, predict


def checkpoint_data(directory, split, indices):
    images = np.load(directory / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(directory / f"{split}_labels.npy", mmap_mode="r")
    return images[indices], labels[indices].astype(np.int32)


def losses(logits, labels):
    return -jnp.sum(jax.nn.log_softmax(logits) * jax.nn.one_hot(labels, 10), axis=-1)


def compile_function(function, *operands, stablehlo=None):
    start = time.perf_counter()
    lowered = jax.jit(function).lower(*operands)
    lower_s = time.perf_counter() - start
    if stablehlo is not None:
        stablehlo.write_text(lowered.as_text(), encoding="utf-8")
    start = time.perf_counter()
    compiled = lowered.compile()
    return compiled, {"trace_and_lower_s": lower_s, "compile_and_load_s": time.perf_counter() - start}


def read_mali_smaps(pid):
    text = Path(f"/proc/{pid}/smaps").read_text(encoding="utf-8", errors="replace")
    in_mali = False
    vma_count = 0
    size_kb = 0
    rss_kb = 0
    pss_kb = 0
    for line in text.splitlines():
        if len(line) > 20 and "-" in line[:20] and " " in line:
            in_mali = "/dev/mali" in line
            if in_mali:
                vma_count += 1
        elif in_mali:
            if line.startswith("Size:"):
                size_kb += int(line.split()[1])
            elif line.startswith("Rss:"):
                rss_kb += int(line.split()[1])
            elif line.startswith("Pss:"):
                pss_kb += int(line.split()[1])
    return {"vma_count": vma_count, "size_kb": size_kb, "rss_kb": rss_kb, "pss_kb": pss_kb}


def read_dumpsys_meminfo(pid):
    text = subprocess.check_output(["/system/bin/dumpsys", "meminfo", str(pid)], text=True)
    gl_match = re.search(r"^\s*GL mtrack\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", text, re.M)
    gfx_match = re.search(r"^\s*Graphics:\s+(\d+)\s+(\d+)", text, re.M)
    total_pss_match = re.search(r"TOTAL PSS:\s+(\d+)\s+TOTAL RSS:\s+(\d+)", text)
    return {
        "gl_mtrack_pss_kb": int(gl_match[1]) if gl_match else None,
        "gl_mtrack_rss_kb": int(gl_match[5]) if gl_match else None,
        "graphics_pss_kb": int(gfx_match[1]) if gfx_match else None,
        "graphics_rss_kb": int(gfx_match[2]) if gfx_match else None,
        "total_pss_kb": int(total_pss_match[1]) if total_pss_match else None,
        "total_rss_kb": int(total_pss_match[2]) if total_pss_match else None,
    }


def memory(wpid):
    return {
        "python_bytes": process_memory(os.getpid()),
        "worker_bytes": process_memory(wpid),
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
    wpid = os.environ.get("MALI_WORKER_PID")
    dtype = jnp.float32 if args.precision == "fp32" else jnp.float16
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

    print(f"Compiling tiny-vit {args.platform} {args.precision} batch={args.batch}", flush=True)
    train, train_compile = compile_function(step, state, *batches[0], stablehlo=args.stablehlo)
    print(f"Training compilation: {json.dumps(train_compile)}", flush=True)
    jax.block_until_ready(train(state, *batches[0]))

    smaps_pre = read_mali_smaps(wpid) if (wpid and args.sample_memory) else None
    meminfo_pre = read_dumpsys_meminfo(wpid) if (wpid and args.sample_memory) else None

    stop_event = threading.Event()
    smaps_samples = []
    meminfo_samples = []

    def smaps_loop():
        t0 = time.perf_counter()
        while not stop_event.is_set():
            try:
                sample = read_mali_smaps(wpid)
                sample["t_s"] = time.perf_counter() - t0
                smaps_samples.append(sample)
            except OSError:
                break
            time.sleep(0.005)

    def meminfo_loop():
        t0 = time.perf_counter()
        while not stop_event.is_set():
            try:
                sample = read_dumpsys_meminfo(wpid)
                sample["t_s"] = time.perf_counter() - t0
                meminfo_samples.append(sample)
            except Exception:
                break

    threads = []
    if wpid and args.sample_memory:
        threads.append(threading.Thread(target=smaps_loop, daemon=True))
        threads.append(threading.Thread(target=meminfo_loop, daemon=True))
        for th in threads:
            th.start()

    trajectory = []
    start = time.perf_counter()
    for x, y in batches:
        state, loss = jax.block_until_ready(train(state, x, y))
        trajectory.append(loss)
    train_s = time.perf_counter() - start

    if threads:
        stop_event.set()
        for th in threads:
            th.join(timeout=5)

    train_memory = memory(wpid)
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

    smaps_summary = None
    meminfo_summary = None
    if args.sample_memory and wpid:
        smaps_summary = {
            "pre_train": smaps_pre,
            "sample_count": len(smaps_samples),
            "peak_size_kb": max((s["size_kb"] for s in smaps_samples), default=0),
            "min_size_kb": min((s["size_kb"] for s in smaps_samples), default=0),
            "peak_vma_count": max((s["vma_count"] for s in smaps_samples), default=0),
            "peak_rss_kb": max((s["rss_kb"] for s in smaps_samples), default=0),
            "peak_pss_kb": max((s["pss_kb"] for s in smaps_samples), default=0),
        }
        gfx_vals = [s["graphics_pss_kb"] for s in meminfo_samples if s["graphics_pss_kb"] is not None]
        pss_vals = [s["total_pss_kb"] for s in meminfo_samples if s["total_pss_kb"] is not None]
        meminfo_summary = {
            "pre_train": meminfo_pre,
            "sample_count": len(meminfo_samples),
            "samples": meminfo_samples,
            "peak_graphics_kb": max(gfx_vals, default=None),
            "min_graphics_kb": min(gfx_vals, default=None),
            "peak_total_pss_kb": max(pss_vals, default=None),
        }

    result = {
        "jax_version": jax.__version__,
        "device": device.device_kind,
        "model": "tiny-vit",
        "platform": args.platform,
        "precision": args.precision,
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
        "examples_per_s": args.steps * args.batch / train_s,
        "training_loss": [float(value) for value in loss_values],
        "validation": {
            "examples": args.eval_examples,
            "loss": total_loss / args.eval_examples,
            "correct": total_correct,
            "accuracy": total_correct / args.eval_examples,
        },
        "at_training_end": train_memory,
        "at_evaluation_end": memory(wpid),
        "smaps_mali": smaps_summary,
        "dumpsys_meminfo": meminfo_summary,
    }
    print("VISION_RESULT " + json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--stablehlo", type=Path)
    parser.add_argument("--sample-memory", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
