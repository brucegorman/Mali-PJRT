"""Run the cooled, paired FP32 ResNet-8 im2col comparison on the phone."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
from statistics import median
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2]
sys.path.insert(0, str(BENCH))
from run_vision_y36m import LOSS_ATOL, LOSS_RTOL, WEIGHT_RELATIVE_L2, shell, thermal, wait_cool, write_json


CASES = ("cpu-native", "cpu-im2col", "mali-im2col")
START_STEPS = {2: 560, 8: 264, 16: 156}
REPEATS = 3
COOLDOWN_S = 20
MAX_CELSIUS = 38
MIN_SECONDS = 10
SOURCES = ("vision_models.py", "vision_trial.py", "prepare_cifar10.py", "vision_memory_probe.py")


def adb(*args):
    subprocess.run(["adb", *map(str, args)], check=True)


def trial(args, batch, steps, case, index, remote, *, cooldown_s=COOLDOWN_S):
    label = f"{case}-b{batch}-s{steps}-r{index}"
    result_path = args.scratch / f"{label}.json"
    checkpoint_path = args.scratch / f"{label}.npy"
    if result_path.is_file() and checkpoint_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))

    before = wait_cool(cooldown_s, MAX_CELSIUS)
    print(f"Running {label} at {before['celsius']}", flush=True)
    platform = case.split("-")[0]
    checkpoint = remote / f"{label}.npy"
    command = ["env", "MALI_IREE_TUNING_SPEC=", "sh", args.phone_dir / "pjrt/run_on_phone.sh",
               "--python" if platform == "mali" else "--script", args.phone_dir / "vision_trial.py",
               "--model", "resnet-8", "--platform", platform, "--precision", "fp32", "--batch", batch,
               "--steps", steps, "--data", args.phone_dir / "cifar10", "--checkpoint", checkpoint]
    if "im2col" in case:
        command.append("--resnet-im2col")
        if case.endswith("pad4"):
            command.append("--resnet-pad-stem")
        if index == 1 and platform == "mali":
            command.extend(["--stablehlo", remote / f"b{batch}-s{steps}-training.mlir"])
    log = args.scratch / f"{label}.log"
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(["adb", "shell", "-T", shlex.join(map(str, command))],
                       stdout=output, stderr=subprocess.STDOUT, check=True, timeout=1200)
    line = next(line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("VISION_RESULT "))
    row = json.loads(line.removeprefix("VISION_RESULT "))
    row.update(case=case, label=label, repeat=index, thermal_before=before, thermal_after=thermal())
    adb("pull", checkpoint, checkpoint_path)
    if index == 1 and platform == "mali":
        export = f"b{batch}-s{steps}-training.mlir"
        adb("pull", remote / export, args.scratch / export)
        assert b"stablehlo.convolution" not in (args.scratch / export).read_bytes()
    write_json(result_path, row)
    print(f"{label} {row['train_s']:.3f} s, {row['examples_per_s']:.2f} images/s", flush=True)
    return row


def check_quality(row, ref, scratch, *, reference_dir=None):
    for key in ("model", "steps", "batch", "seed", "learning_rate", "training_indices_sha256", "validation_indices_sha256"):
        assert row[key] == ref[key], key
    x = np.load(scratch / f"{row['label']}.npy", allow_pickle=False).astype(np.float64)
    y = np.load((reference_dir or scratch) / f"{ref['label']}.npy", allow_pickle=False).astype(np.float64)
    diff = x - y
    diff_sq, ref_sq = float(diff @ diff), float(y @ y)
    loss, expected = np.asarray(row["training_loss"]), np.asarray(ref["training_loss"])
    loss_close = np.isclose(loss, expected, atol=LOSS_ATOL, rtol=LOSS_RTOL)
    violations = np.flatnonzero(~loss_close)
    return {"reference": ref["label"], "weight_delta_squared_sum": diff_sq, "reference_weight_squared_sum": ref_sq,
            "relative_l2": (diff_sq / ref_sq)**0.5, "max_absolute_loss_error": float(np.max(np.abs(loss - expected))),
            "loss_pass": bool(np.all(loss_close)),
            "first_loss_violation_update": int(violations[0] + 1) if len(violations) else None,
            "weights_pass": (diff_sq / ref_sq)**0.5 <= WEIGHT_RELATIVE_L2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", required=True, type=PurePosixPath)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, choices=START_STEPS, default=list(START_STEPS))
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    remote = args.phone_dir / "im2col-round2"
    shell("mkdir", "-p", remote)
    for source in SOURCES:
        adb("push", BENCH / source, args.phone_dir / source)
    compiler = args.phone_dir / "site-packages/iree/compiler/_mlir_libs/libIREECompiler.so"
    hashes = shell("sha256sum", args.phone_dir / "pjrt/mali_worker", compiler).splitlines()
    manifest = {"android_fingerprint": shell("getprop", "ro.build.fingerprint").strip(),
                "power_at_start": shell("dumpsys", "battery").splitlines(),
                "prepared_dataset": json.loads(shell("cat", args.phone_dir / "cifar10/source.json")),
                "runtime_sha256": {PurePosixPath(path).name: sha for sha, path in (line.split() for line in hashes)},
                "source_sha256": {name: hashlib.sha256((BENCH / name).read_bytes()).hexdigest() for name in SOURCES},
                "repeats": REPEATS, "cooldown_s": COOLDOWN_S, "max_start_c": MAX_CELSIUS,
                "minimum_training_s": MIN_SECONDS, "loss_atol": LOSS_ATOL, "loss_rtol": LOSS_RTOL,
                "weight_relative_l2_limit": WEIGHT_RELATIVE_L2}
    manifest_path = args.scratch / "manifest.json"
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if {k: v for k, v in prior.items() if k != "power_at_start"} != {
                k: v for k, v in manifest.items() if k != "power_at_start"}:
            raise ValueError("Use a new scratch directory for a different source, device, or configuration")
        manifest = prior
    write_json(manifest_path, manifest)
    results = {"manifest": manifest, "batches": [], "rejected_short_windows": []}
    for batch in args.batches:
        steps = START_STEPS[batch]
        while True:
            rows = []
            for index in range(1, REPEATS + 1):
                offset = (index - 1 + list(START_STEPS).index(batch)) % len(CASES)
                for case in CASES[offset:] + CASES[:offset]:
                    row = trial(args, batch, steps, case, index, remote)
                    rows.append(row)
                    if row["train_s"] < MIN_SECONDS:
                        break
                if rows[-1]["train_s"] < MIN_SECONDS:
                    break
            if rows[-1]["train_s"] >= MIN_SECONDS:
                break
            results["rejected_short_windows"].append({"batch": batch, "steps": steps, "trials": rows})
            steps = (3 * steps + 1) // 2
        for row in rows:
            ref = next(r for r in rows if r["case"] == "cpu-native" and r["repeat"] == row["repeat"])
            row["quality_vs_cpu_native"] = check_quality(row, ref, args.scratch)
        medians = {case: median(r["examples_per_s"] for r in rows if r["case"] == case) for case in CASES}
        valid = {case: all(r["quality_vs_cpu_native"]["loss_pass"] and r["quality_vs_cpu_native"]["weights_pass"]
                           for r in rows if r["case"] == case) for case in CASES}
        best = max((k for k in CASES[:2] if valid[k]), key=medians.__getitem__)
        results["batches"].append({"batch": batch, "steps": steps, "trials": rows, "median_images_per_s": medians,
                                   "quality_pass": valid, "best_cpu": best,
                                   "mali_over_best_cpu": medians["mali-im2col"] / medians[best] if valid["mali-im2col"] else None})
        write_json(args.scratch / "round2.json", results)


if __name__ == "__main__":
    main()
