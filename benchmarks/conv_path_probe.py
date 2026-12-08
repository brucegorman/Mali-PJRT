"""Compare a split ResNet-8 convolution with a named ungrouped convolution on Android."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np


def native_module(batch, prepad):
    image = f"tensor<{batch}x32x32x16xf32>"
    padded = f"tensor<{batch}x34x34x16xf32>"
    weights = "tensor<3x3x16x16xf32>"
    pad = "" if prepad else f"""
    %padded = tensor.pad %x low[0, 1, 1, 0] high[0, 1, 1, 0] {{
    ^bb0(%n: index, %h: index, %column: index, %c: index):
      tensor.yield %zero : f32
    }} : {image} to {padded}"""
    return f"""module {{
  func.func @main(%x: {padded if prepad else image}, %w: {weights}) -> {image} {{
    %zero = arith.constant 0.0 : f32{pad}
    %empty = tensor.empty() : {image}
    %init = linalg.fill ins(%zero : f32) outs(%empty : {image}) -> {image}
    %result = linalg.conv_2d_nhwc_hwcf {{
      dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>
    }} ins({'%x' if prepad else '%padded'}, %w : {padded}, {weights}) outs(%init : {image}) -> {image}
    return %result : {image}
  }}
}}
"""


def compiler(*arguments):
    return [os.environ["MALI_GLIBC_LOADER"], "--library-path", os.environ["MALI_GLIBC_LIBRARIES"],
            os.environ["MALI_IREE_COMPILER"], *arguments]


def run(arguments, *, directory, **options):
    return subprocess.run(list(map(str, arguments)), cwd=directory, check=True, **options)


def probe(args, batch):
    directory = args.output / f"b{batch}"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(32 + batch)
    x = rng.standard_normal((batch, 32, 32, 16), dtype=np.float32)
    w = rng.standard_normal((3, 3, 16, 16), dtype=np.float32) * np.float32(0.08)
    np.save(directory / "w.npy", w)

    def conv(x, w, groups, padding):
        return jax.lax.conv_general_dilated(x, w, (1, 1), padding,
                                            dimension_numbers=("NHWC", "HWIO", "NHWC"),
                                            feature_group_count=groups)

    expected = np.asarray(jax.jit(lambda x, w: conv(x, w, 1, "SAME"))(x, w))
    native_input = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0))) if args.prepad else x
    split_input = np.concatenate((native_input, native_input), axis=-1) if args.prepad else x

    def split_conv(x, w):
        if args.prepad:
            return conv(x, w, 2, "VALID")
        return conv(jnp.concatenate((x, x), axis=-1), w, 2, "SAME")

    np.save(directory / "named-input.npy", native_input)
    np.save(directory / "split-input.npy", split_input)
    (directory / "split.mlir").write_text(jax.jit(split_conv).lower(split_input, w).as_text())
    (directory / "named.mlir").write_text(native_module(batch, args.prepad))
    results = {}
    for case, dialect in (("split", "stablehlo"), ("named", "none")):
        start = time.perf_counter()
        run(compiler(f"{case}.mlir", f"--iree-input-type={dialect}", "--iree-hal-target-device=vulkan",
                     "--iree-vulkan-target=mali-g57", "-o", f"{case}.vmfb"), directory=directory)
        compile_s = time.perf_counter() - start
        run(compiler(f"{case}.mlir", f"--iree-input-type={dialect}", "--iree-hal-target-device=vulkan",
                     "--iree-vulkan-target=mali-g57", "--compile-to=flow", "-o", f"{case}-flow.mlir"),
            directory=directory)
        common = ["--device=vulkan", f"--module={case}.vmfb", "--function=main",
                  f"--input=@{case}-input.npy", "--input=@w.npy"]
        run([args.runner, *common, f"--output=@{case}.npy"], directory=directory, capture_output=True)
        actual = np.load(directory / f"{case}.npy", allow_pickle=False)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        results[case] = {"compile_s": compile_s, "max_abs_error_vs_cpu": float(np.max(np.abs(actual - expected))),
                         "real_ms": [], "vmfb_sha256": hashlib.sha256((directory / f"{case}.vmfb").read_bytes()).hexdigest()}

    for i, case in enumerate(("split", "named", "named", "split")):
        bench = run([args.benchmark, "--device=vulkan", f"--module={case}.vmfb", "--function=main",
                     f"--input=@{case}-input.npy", "--input=@w.npy", "--benchmark_min_time=12x", "--benchmark_format=json"],
                    directory=directory, capture_output=True, text=True)
        (directory / f"{i}-{case}.json").write_text(bench.stdout)
        row, = json.loads(bench.stdout)["benchmarks"]
        scale = {"ns": 1e-6, "us": 1e-3, "ms": 1, "s": 1e3}[row["time_unit"]]
        results[case]["real_ms"].append(row["real_time"] * scale)

    return {"batch": batch, "padded_and_duplicated_outside_graph": args.prepad, "results": results,
            "split_over_named_wall_time": median(results["split"]["real_ms"]) / median(results["named"]["real_ms"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=(2, 8, 16))
    parser.add_argument("--prepad", action="store_true", help="Prepare padding and split inputs outside the timed graph")
    args = parser.parse_args()
    jax.config.update("jax_platforms", "cpu")
    rows = []
    for batch in args.batches:
        rows.append(probe(args, batch))
        (args.output / "probe-results.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(rows[-1]), flush=True)


if __name__ == "__main__":
    main()
