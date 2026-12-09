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
    split_standard = args.platform == "mali" and args.model != "tiny-vit"
    initial = parameters(args.model, args.seed, resnet_pad_stem=args.resnet_pad_stem)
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
        return predict(args.model, weights, x, dtype, split_standard,
                       im2col=args.resnet_im2col, vit_pack_dx=args.vit_pack_dx)

    def step(current, x, y):
        p, momentum = current
        value, gradient = jax.value_and_grad(lambda w: losses(forward(w, x), y).mean())(p)
        momentum = 0.9 * momentum + gradient
        return (p - args.learning_rate * momentum, momentum), value

    print(f"Compiling {args.model} {args.platform} {args.precision} batch={args.batch}", flush=True)
    train, train_compile = compile_function(step, state, *batches[0], stablehlo=args.stablehlo,
                                            conv_free=args.resnet_im2col)
    print(f"Training compilation: {json.dumps(train_compile)}", flush=True)
    jax.block_until_ready(train(state, *batches[0]))

    trajectory = []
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
        "standard_conv": ("im2col-pad4" if args.resnet_pad_stem else "im2col") if args.resnet_im2col else (
            ("output-channel-split" if split_standard else "native") if args.model != "tiny-vit" else None),
        "vit_pack_dx": args.vit_pack_dx,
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
    parser.add_argument("--resnet-im2col", action="store_true", help="Lower the ResNet-8 spatial convolutions to matmul")
    parser.add_argument("--resnet-pad-stem", action="store_true", help="Append an all-zero fourth stem channel to ResNet im2col")
    parser.add_argument("--vit-pack-dx", action="store_true", help="Materialize the transposed linear weights for Tiny ViT dX")
    parser.add_argument("--stablehlo", type=Path, help="Export the training StableHLO before compilation")
    parser.add_argument("--profile-dispatches", action="store_true", help="Mark updates for the Vulkan timestamp worker")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_examples, args.eval_batch) < 1 or args.eval_examples % args.eval_batch:
        parser.error("Batch and step counts must be positive; evaluation examples must be a multiple of eval batch")
    if args.resnet_im2col and args.model != "resnet-8":
        parser.error("--resnet-im2col requires resnet-8")
    if args.resnet_pad_stem and not args.resnet_im2col:
        parser.error("--resnet-pad-stem requires --resnet-im2col")
    if args.vit_pack_dx and args.model != "tiny-vit":
        parser.error("--vit-pack-dx requires tiny-vit")
    run(args)


if __name__ == "__main__":
    main()
