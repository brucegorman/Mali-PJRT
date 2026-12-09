"""Compile and run one CIFAR-10 training trial on an Android CPU or Mali GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from prepare_cifar10 import CIFAR10_SHA256
from vision_memory_probe import process_memory
from vision_models import MODELS, parameters, predict


def checkpoint_data(directory, split, indices):
    images = np.load(directory / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(directory / f"{split}_labels.npy", mmap_mode="r")
    return images[indices], labels[indices].astype(np.int32)


def losses(logits, labels):
    return -jnp.sum(jax.nn.log_softmax(logits) * jax.nn.one_hot(labels, 10), axis=-1)


def compile_function(function, *operands):
    start = time.perf_counter()
    lowered = jax.jit(function).lower(*operands)
    if os.environ.get("RESNET_NATIVE") == "1":
        path = Path(os.environ["RESNET_COMPILE_TEXT"]).with_name("eval-stablehlo.mlir")
        path.write_text(lowered.as_text())
        os.environ["RESNET_COMPILE_TEXT"] = str(path)
    lower_s = time.perf_counter() - start
    start = time.perf_counter()
    compiled = lowered.compile()
    return compiled, {"trace_and_lower_s": lower_s, "compile_and_load_s": time.perf_counter() - start}


def memory():
    return {"python_bytes": process_memory(os.getpid()),
            "worker_bytes": process_memory(os.environ.get("MALI_WORKER_PID"))}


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
    native = os.environ.get("RESNET_NATIVE") == "1"
    split_standard = args.platform == "mali" and not native
    initial = parameters(args.model, args.seed)
    offsets = np.cumsum([0, *(p.size for p in initial)]).tolist()
    flat = np.concatenate([p.ravel() for p in initial])
    state = jax.device_put((flat, np.zeros_like(flat)), device)

    training_indices = np.random.default_rng(args.seed + 1).permutation(metadata["train"])
    training_indices = training_indices[:args.steps * args.batch].reshape(args.steps, args.batch)
    images, labels = checkpoint_data(args.data, "train", training_indices)
    batches = [jax.device_put((x, y), device) for x, y in zip(images, labels, strict=True)]
    del images, labels
    jax.block_until_ready((state, batches))

    def forward(p, x):
        weights = tuple(p[start:stop].reshape(w.shape)
                        for w, start, stop in zip(initial, offsets[:-1], offsets[1:], strict=True))
        return predict(args.model, weights, x, dtype, split_standard)

    def step(current, x, y):
        p, momentum = current
        value, gradient = jax.value_and_grad(lambda w: losses(forward(w, x), y).mean())(p)
        momentum = 0.9 * momentum + gradient
        return (p - args.learning_rate * momentum, momentum), value

    print(f"Compiling {args.model} {args.platform} {args.precision} batch={args.batch}", flush=True)
    tag = f"resnet-b{args.batch}"
    directory = args.checkpoint.parent
    lowered = jax.jit(step).lower(state, *batches[0])
    exported = directory / (tag + "-stablehlo.mlir")
    exported.write_text(lowered.as_text())
    if native:
        os.environ["RESNET_COMPILE_TEXT"] = str(exported)
        os.environ["RESNET_REAL_IREE_COMPILER"] = os.environ["MALI_IREE_COMPILER"]
        os.environ["MALI_IREE_COMPILER"] = os.environ["RESNET_COMPILER_SHIM"]
        os.environ["RESNET_COMPILER_PYTHON"] = str(Path(os.environ["PYTHONHOME"]) / "bin/python3.11")
    start = time.perf_counter()
    train = lowered.compile()
    train_compile = {"trace_and_lower_s": 0, "compile_and_load_s": time.perf_counter() - start}
    print(f"Training compilation: {json.dumps(train_compile)}", flush=True)
    jax.block_until_ready(train(state, *batches[0]))

    trajectory = []
    start = time.perf_counter()
    for update, (x, y) in enumerate(batches, 1):
        print(f"RESNET_BEGIN {update}", flush=True)
        step_start = time.perf_counter_ns()
        state, loss = jax.block_until_ready(train(state, x, y))
        step_elapsed = time.perf_counter_ns() - step_start
        print(f"RESNET_END {update} {step_elapsed}", flush=True)
        trajectory.append(loss)
    train_s = time.perf_counter() - start
    train_memory = memory()
    if any(array.device != device or array.dtype != jnp.float32 for array in state):
        raise RuntimeError(f"Expected FP32 parameters and momentum on {device}")
    print(f"Training completed in {train_s:.3f} s", flush=True)

    eval_indices = np.random.default_rng(args.seed + 2).permutation(metadata["test"])[:args.eval_examples]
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
        "jax_version": jax.__version__, "device": device.device_kind, "model": args.model,
        "platform": args.platform, "precision": args.precision, "batch": args.batch, "steps": args.steps,
        "seed": args.seed, "learning_rate": args.learning_rate, "parameters": int(weights.size),
        "standard_conv": ("output-channel-split" if split_standard else "native") if args.model != "tiny-vit" else None,
        "training_indices_sha256": hashlib.sha256(training_indices.astype("<i4").tobytes()).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(eval_indices.astype("<i4").tobytes()).hexdigest(),
        "training_compile": train_compile, "evaluation_compile": eval_compile,
        "train_s": train_s, "examples_per_s": args.steps * args.batch / train_s,
        "training_loss": [float(value) for value in loss_values],
        "validation": {"examples": args.eval_examples, "loss": total_loss / args.eval_examples,
                       "correct": total_correct, "accuracy": total_correct / args.eval_examples},
        "at_training_end": train_memory, "at_evaluation_end": memory(),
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
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_examples, args.eval_batch) < 1 or args.eval_examples % args.eval_batch:
        parser.error("Batch and step counts must be positive; evaluation examples must be a multiple of eval batch")
    run(args)


if __name__ == "__main__":
    main()
