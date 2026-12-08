"""Stage CIFAR-10 and run a cooled, paired CPU/Mali training sweep via ADB."""

from itertools import product
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
from statistics import median
import subprocess
import time

import numpy as np

from prepare_cifar10 import CIFAR10_SHA256


HERE = Path(__file__).resolve().parent
MODELS = ("tiny-vit", "mobilenet-v2-small", "resnet-8")
CONDITIONS = (("cpu", "fp32"), ("mali", "fp32"), ("cpu", "mixed"), ("mali", "mixed"))
PHONE_FILES = ("prepare_cifar10.py", "vision_models.py", "vision_trial.py", "vision_memory_probe.py")
LOSS_ATOL = 0.01
LOSS_RTOL = 0.003
WEIGHT_RELATIVE_L2 = 0.01


def adb(*args):
    return subprocess.check_output(["adb", *map(str, args)], encoding="utf-8", errors="replace")


def shell(*args):
    return adb("shell", "-T", shlex.join(map(str, args)))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def thermal():
    output = shell("dumpsys", "thermalservice")
    current = output.partition("Current temperatures from HAL:")[2]
    temperatures = {name: float(value) for value, name in re.findall(
        r"Temperature\{mValue=([\d.]+), mType=\d+, mName=(\w+),", current)}
    status = re.search(r"Thermal Status:\s*(\d+)", output)
    return {"status": int(status[1]) if status else None, "celsius": temperatures}


def wait_cool(cooldown, cap):
    time.sleep(cooldown)
    deadline = time.monotonic() + 240
    while True:
        reading = thermal()
        temperatures = reading["celsius"]
        sensors = [temperatures[name] for name in ("CPU", "GPU") if name in temperatures]
        if sensors and max(sensors) <= cap and reading["status"] == 0:
            return reading
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Phone did not meet the start condition {cap} C: {reading}")
        time.sleep(5)


def trial(args, remote, package, model, batch, platform, precision, index):
    label = f"{model}-b{batch}-{platform}-{precision}-r{index}"
    result_path = args.output / f"{label}.json"
    checkpoint = args.output / f"{label}.npy"
    if result_path.is_file() and checkpoint.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))

    print(f"Cooling before {label}", flush=True)
    start_temperature = wait_cool(args.cooldown, args.max_start_celsius)
    device_checkpoint = remote / f"{label}.npy"
    command = ["env", "MALI_ALLOCATOR_STATS=1", "MALI_IREE_TUNING_SPEC=", "sh", package / "run_on_phone.sh",
               "--python" if platform == "mali" else "--script", remote / "vision_trial.py",
               "--model", model, "--batch", batch, "--platform", platform, "--precision", precision,
               "--data", remote / "cifar10", "--checkpoint", device_checkpoint, "--steps", args.steps,
               "--eval-examples", args.eval_examples, "--eval-batch", args.eval_batch]
    print(f"Running {label} at {start_temperature['celsius']}", flush=True)
    argv = ["adb", "shell", "-T", shlex.join(map(str, command))]
    with (args.output / f"{label}.log").open("w", encoding="utf-8") as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    text = (args.output / f"{label}.log").read_text(encoding="utf-8")
    result_line = next(line for line in text.splitlines() if line.startswith("VISION_RESULT "))
    result = json.loads(result_line.removeprefix("VISION_RESULT "))
    statistics = [json.loads(line.removeprefix("MALI_ALLOCATOR_STATS "))
                  for line in text.splitlines() if line.startswith("MALI_ALLOCATOR_STATS ")]
    if platform == "mali" and (len(statistics) != 1 or not statistics[0]):
        raise RuntimeError("Mali worker did not emit allocator statistics")
    result.update({"label": label, "round": index, "thermal_before": start_temperature,
                   "thermal_after": thermal(), "iree_allocator": statistics[0] if statistics else None})
    adb("pull", device_checkpoint, checkpoint)
    write_json(result_path, result)
    print(f"{label}: {result['train_s']:.3f} s, {result['examples_per_s']:.2f} images/s, "
          f"compile/load {result['training_compile']['compile_and_load_s']:.2f} s", flush=True)
    return result


def compare(candidate, reference, output):
    keys = ("model", "batch", "steps", "seed", "training_indices_sha256", "validation_indices_sha256")
    if any(candidate[key] != reference[key] for key in keys):
        raise ValueError("Attempted to compare unmatched sample sequences or model settings")
    loss = np.asarray(candidate["training_loss"])
    expected = np.asarray(reference["training_loss"])
    weights = np.load(output / f"{candidate['label']}.npy").astype(np.float64)
    expected_weights = np.load(output / f"{reference['label']}.npy").astype(np.float64)
    error = float(np.linalg.norm(weights - expected_weights) / np.linalg.norm(expected_weights))
    return {"reference": reference["label"], "max_abs_loss_error": float(np.max(np.abs(loss - expected))),
            "relative_l2_checkpoint_error": error,
            "pass": bool(np.allclose(loss, expected, atol=LOSS_ATOL, rtol=LOSS_RTOL)
                         and error <= WEIGHT_RELATIVE_L2)}


def summarize(runs, output, repeats):
    comparisons = []
    for model, batch in sorted({(r["model"], r["batch"]) for r in runs}):
        cases = [r for r in runs if (r["model"], r["batch"]) == (model, batch)]
        controls = {(r["round"], r["precision"]): r for r in cases if r["platform"] == "cpu"}
        configurations = {}
        for platform, precision in CONDITIONS:
            trials = [r for r in cases if (r["platform"], r["precision"]) == (platform, precision)]
            for result in trials:
                reference = controls.get((result["round"], "fp32"))
                matching = controls.get((result["round"], precision))
                result["against_cpu_fp32"] = compare(result, reference, output) if reference else None
                result["against_cpu_same_precision"] = compare(result, matching, output) if matching else None
            if trials:
                configurations[f"{platform}_{precision}"] = {
                    "count": len(trials), "median_train_s": median(r["train_s"] for r in trials),
                    "median_images_per_s": median(r["examples_per_s"] for r in trials),
                    "median_compile_and_load_s": median(r["training_compile"]["compile_and_load_s"] for r in trials),
                    "quality_pass": all(r["against_cpu_fp32"] and r["against_cpu_fp32"]["pass"]
                                        and r["against_cpu_same_precision"] and r["against_cpu_same_precision"]["pass"]
                                        for r in trials),
                }
        row = {"model": model, "batch": batch, "configurations": configurations}
        all_complete = all(configurations.get(f"{d}_{p}", {}).get("count") == repeats for d, p in CONDITIONS)
        if all_complete:
            for platform in ("cpu", "mali"):
                candidates = [k for k, v in configurations.items() if k.startswith(platform) and v["quality_pass"]]
                if candidates:
                    row[f"best_{platform}"] = min(candidates, key=lambda k: configurations[k]["median_train_s"])
            if "best_cpu" in row and "best_mali" in row:
                row["best_over_best_speedup"] = (configurations[row["best_cpu"]]["median_train_s"]
                                                 / configurations[row["best_mali"]]["median_train_s"])
            for precision in ("fp32", "mixed"):
                cpu, mali = configurations[f"cpu_{precision}"], configurations[f"mali_{precision}"]
                if cpu["quality_pass"] and mali["quality_pass"]:
                    row[f"same_precision_{precision}_speedup"] = cpu["median_train_s"] / mali["median_train_s"]
        comparisons.append(row)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, required=True, help="Installed bundle or staged workspace")
    parser.add_argument("--remote-dir", type=PurePosixPath, required=True, help="Writable directory for data and trials")
    parser.add_argument("--archive", type=Path, help="Official CIFAR-10 archive, required for fresh staging")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--batches", nargs="+", type=int, default=[2, 8, 16])
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--eval-examples", type=int, default=128)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--cooldown", type=float, default=30)
    parser.add_argument("--max-start-celsius", type=float, default=38)
    args = parser.parse_args()
    if min(*args.batches, args.steps, args.repeats, args.eval_examples, args.eval_batch) < 1 or args.cooldown < 0:
        parser.error("Counts must be positive and cooldown must be nonnegative")
    if args.eval_examples % args.eval_batch or len(set(args.batches)) != len(args.batches):
        parser.error("Use distinct batches and a multiple of eval batch for evaluation examples")

    args.output.mkdir(parents=True, exist_ok=True)
    remote, package = args.remote_dir, args.phone_dir / "pjrt"
    shell("mkdir", "-p", remote)
    for file in PHONE_FILES:
        adb("push", HERE / file, remote / file)
    if args.archive:
        if digest(args.archive) != CIFAR10_SHA256:
            parser.error("Unexpected archive SHA-256")
        device_archive = remote / args.archive.name
        adb("push", args.archive, device_archive)
        shell("sh", package / "run_on_phone.sh", "--script", remote / "prepare_cifar10.py",
              device_archive, remote / "cifar10")

    data = json.loads(shell("cat", remote / "cifar10/source.json"))
    compiler_dir = args.phone_dir / "site-packages/iree/compiler/_mlir_libs"
    executables = [package / name for name in ("mali_worker", "jax_plugins/mali/libpjrt_mali.so", "iree-lld.sh",
                                               "run_on_phone.sh", "phone_python.py")]
    executables.extend(compiler_dir / name for name in ("iree-compile", "iree-lld", "libIREECompiler.so"))
    binary_digests = {PurePosixPath(path).name: checksum for checksum, path in
                      (line.split(maxsplit=1) for line in shell("sha256sum", *executables).splitlines())}
    manifest = {"device_model": shell("getprop", "ro.product.model").strip(),
                "android_fingerprint": shell("getprop", "ro.build.fingerprint").strip(),
                "phone_files_sha256": binary_digests,
                "benchmark_files_sha256": {name: digest(HERE / name) for name in (*PHONE_FILES, Path(__file__).name)},
                "data": data, "models": list(args.models), "batches": args.batches, "steps": args.steps,
                "eval_examples": args.eval_examples, "eval_batch": args.eval_batch,
                "cooldown_s": args.cooldown, "max_start_celsius": args.max_start_celsius,
                "loss_atol": LOSS_ATOL, "loss_rtol": LOSS_RTOL, "checkpoint_relative_l2": WEIGHT_RELATIVE_L2}
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        parser.error("Existing output belongs to a different benchmark configuration")
    write_json(path, manifest)
    (args.output / "battery.txt").write_text(shell("dumpsys", "battery"), encoding="utf-8")

    runs, errors = [], []
    for index, model, batch in product(range(1, args.repeats + 1), args.models, args.batches):
        rotation = (index - 1 + args.batches.index(batch)) % len(CONDITIONS)
        for platform, precision in CONDITIONS[rotation:] + CONDITIONS[:rotation]:
            try:
                runs.append(trial(args, remote, package, model, batch, platform, precision, index))
            except (RuntimeError, subprocess.SubprocessError, StopIteration) as error:
                errors.append({"model": model, "batch": batch, "platform": platform, "precision": precision,
                               "round": index, "error": str(error)})
                print(f"FAILED {errors[-1]}", flush=True)
            write_json(args.output / "summary.json", {"requested_repeats": args.repeats,
                       "best_configurations": summarize(runs, args.output, args.repeats),
                       "trials": runs, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
