"""Measure stem padding with the Round 2 timing protocol and validate 24 updates."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from statistics import median

import numpy as np

from run_im2col import (BENCH, COOLDOWN_S, LOSS_ATOL, LOSS_RTOL, MAX_CELSIUS, MIN_SECONDS, REPEATS,
                       SOURCES, START_STEPS, WEIGHT_RELATIVE_L2, adb, shell, trial, write_json)


CASES = ("cpu-native", "cpu-im2col-pad4", "mali-im2col-pad4")


def bits(row, directory):
    data = np.load(directory / f"{row['label']}.npy", allow_pickle=False).astype(np.float64)
    if row["case"].endswith("pad4"):
        stem = data[:576].reshape(3, 3, 4, 16)
        return np.concatenate((stem[:, :, :3, :].ravel(), data[576:])), float(np.max(np.abs(stem[:, :, 3, :])))
    return data, None


def quality(row, ref, directory, reference_dir, *, grade=True):
    for key in ("steps", "batch", "seed", "learning_rate", "precision", "training_indices_sha256", "validation_indices_sha256"):
        assert row[key] == ref[key], key
    x, padded_max = bits(row, directory)
    y, _ = bits(ref, reference_dir)
    diff = x - y
    delta_sq, ref_sq = float(diff @ diff), float(y @ y)
    loss, expected = np.asarray(row["training_loss"]), np.asarray(ref["training_loss"])
    violation = np.flatnonzero(~np.isclose(loss, expected, atol=LOSS_ATOL, rtol=LOSS_RTOL))
    relative = (delta_sq / ref_sq) ** 0.5
    result = {"reference": ref["label"], "weight_delta_squared_sum": delta_sq, "reference_weight_squared_sum": ref_sq,
              "relative_l2": relative, "max_absolute_loss_error": float(np.max(np.abs(loss - expected))),
              "first_loss_violation_update": int(violation[0] + 1) if len(violation) else None,
              "max_abs_added_channel_weight": padded_max}
    if grade:
        result.update(loss_pass=not len(violation), weights_pass=relative <= WEIGHT_RELATIVE_L2)
    return result


def same_algorithm_round2(round2, scratch):
    comparisons = []
    for b in round2["batches"]:
        for index in range(1, REPEATS + 1):
            mali, cpu = [next(r for r in b["trials"] if r["case"] == label and r["repeat"] == index)
                         for label in ("mali-im2col", "cpu-im2col")]
            comparisons.append({"batch": b["batch"], "steps": b["steps"], "repeat": index,
                                "mali": mali["label"], **quality(mali, cpu, scratch, scratch, grade=b["batch"] != 2)})
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", required=True, type=PurePosixPath)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--round2", required=True, type=Path)
    parser.add_argument("--round2-short", required=True, type=Path)
    parser.add_argument("--same-algorithm-only", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    round2 = json.loads((args.round2 / "round2.json").read_text(encoding="utf-8"))
    write_json(args.scratch / "im2col-round2-same-algorithm.json", same_algorithm_round2(round2, args.round2))
    if args.same_algorithm_only:
        return
    remote = args.phone_dir / "im2col-pad4"
    shell("mkdir", "-p", remote)
    for name in SOURCES:
        adb("push", BENCH / name, args.phone_dir / name)
    compiler = args.phone_dir / "site-packages/iree/compiler/_mlir_libs/libIREECompiler.so"
    hashes = shell("sha256sum", args.phone_dir / "pjrt/mali_worker", compiler).splitlines()
    metadata = {"android_fingerprint": shell("getprop", "ro.build.fingerprint").strip(),
                "battery_before": shell("dumpsys", "battery").splitlines(),
                "prepared_dataset": json.loads(shell("cat", args.phone_dir / "cifar10/source.json")),
                "runtime_sha256": {PurePosixPath(p).name: sha for sha, p in (line.split() for line in hashes)},
                "source_sha256": {name: hashlib.sha256((BENCH / name).read_bytes()).hexdigest() for name in SOURCES},
                "repeats": REPEATS, "cooldown_s": COOLDOWN_S, "max_start_c": MAX_CELSIUS, "min_training_s": MIN_SECONDS,
                "loss_atol": LOSS_ATOL, "loss_rtol": LOSS_RTOL, "weight_relative_l2_limit": WEIGHT_RELATIVE_L2}
    result = {"manifest": metadata, "timed": [], "short": [], "rejected_short_windows": []}
    for batch in START_STEPS:
        steps = START_STEPS[batch]
        while True:
            rows = []
            for index in range(1, REPEATS + 1):
                start = (index - 1 + list(START_STEPS).index(batch)) % len(CASES)
                for case in CASES[start:] + CASES[:start]:
                    row = trial(args, batch, steps, case, index, remote)
                    rows.append(row)
                    if row["train_s"] < MIN_SECONDS:
                        break
                if rows[-1]["train_s"] < MIN_SECONDS:
                    break
            if rows[-1]["train_s"] >= MIN_SECONDS:
                break
            result["rejected_short_windows"].append({"batch": batch, "steps": steps, "trials": rows})
            steps = (steps * 3 + 1) // 2
        old = next(r for r in round2["batches"] if r["batch"] == batch)
        rates = {case: median(r["examples_per_s"] for r in rows if r["case"] == case) for case in CASES}
        rates["cpu-im2col-round2"] = old["median_images_per_s"]["cpu-im2col"]
        best = max((k for k in rates if k.startswith("cpu")), key=rates.__getitem__)
        for row in rows:
            if row["case"] == "mali-im2col-pad4":
                ref = next(r for r in rows if r["case"] == "cpu-im2col-pad4" and r["repeat"] == row["repeat"])
                row["quality_vs_cpu_pad4"] = quality(row, ref, args.scratch, args.scratch, grade=batch != 2)
                if batch == 2:
                    ref = next(r for r in rows if r["case"] == "cpu-native" and r["repeat"] == row["repeat"])
                    row["drift_vs_cpu_native"] = quality(row, ref, args.scratch, args.scratch, grade=False)
        result["timed"].append({"batch": batch, "steps": steps, "trials": rows, "median_images_per_s": rates,
                                "best_cpu": best, "mali_over_best_cpu": rates["mali-im2col-pad4"] / rates[best],
                                "round2_unpadded_mali_images_per_s": old["median_images_per_s"]["mali-im2col"]})
        write_json(args.scratch / "pad4.json", result)

    references = json.loads((args.round2_short / "check24.json").read_text(encoding="utf-8"))
    for b in references:
        batch = b["batch"]
        cpu = trial(args, batch, 24, "cpu-im2col-pad4", 1, remote, cooldown_s=0)
        native = trial(args, batch, 24, "cpu-native", 1, remote, cooldown_s=0)
        mali = trial(args, batch, 24, "mali-im2col-pad4", 1, remote, cooldown_s=0)
        old_mali = next(r for r in b["im2col"] if r["platform"] == "mali")
        old_cpu = next(r for r in b["im2col"] if r["platform"] == "cpu")
        result["short"].append({"batch": batch, "padded_cpu": cpu, "padded_mali": mali, "native_cpu": native,
                                "against_unpadded_mali": quality(mali, old_mali, args.scratch, args.round2_short),
                                "against_unpadded_cpu": quality(mali, old_cpu, args.scratch, args.round2_short),
                                "against_native_cpu": quality(mali, native, args.scratch, args.scratch),
                                "against_padded_cpu": quality(mali, cpu, args.scratch, args.scratch)})
        write_json(args.scratch / "pad4.json", result)


if __name__ == "__main__":
    main()
