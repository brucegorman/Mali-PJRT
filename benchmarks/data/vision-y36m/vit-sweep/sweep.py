"""Run Tiny ViT capacity, performance and numerical trials on the Android phone."""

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
from run_vision_y36m import (LOSS_ATOL, LOSS_RTOL, PHONE_FILES, WEIGHT_RELATIVE_L2,
                             adb, shell, thermal, wait_cool, write_json)


CASES = ("cpu-fp32", "cpu-mixed", "mali-fp32", "mali-mixed")
INITIAL_STEPS = {2: 420, 4: 370, 8: 315, 16: 225, 32: 180, 48: 140, 64: 125}
MIN_SECONDS = 10
COOLDOWN = 20
MAX_START = 38


def lines_with(text, prefix):
    return [json.loads(line.removeprefix(prefix)) for line in text.splitlines() if line.startswith(prefix)]


def run(args, batch, steps, case, label, *, trace=False, eval_examples=128, export=False, probe=False, extra_flags=()):
    folder = args.scratch
    result = folder / f"{label}.json"
    if result.exists():
        return json.loads(result.read_text(encoding="utf-8"))
    before = wait_cool(COOLDOWN, MAX_START)
    phone = args.phone_dir
    remote = phone / "vit-sweep"
    platform, precision = case.split("-")
    package = phone / ("trace-pjrt" if trace else "pjrt")
    checkpoint = remote / f"{label}.npy"
    command = ["env", "MALI_ALLOCATOR_STATS=1", "MALI_IREE_TUNING_SPEC="]
    if trace:
        command.append("MALI_VULKAN_TIMESTAMPS=1")
    command.extend(["sh", package / "run_on_phone.sh", "--python" if platform == "mali" else "--script",
                    phone / "vision_trial.py", "--model", "tiny-vit", "--batch", batch, "--platform", platform,
                    "--precision", precision, "--data", phone / "cifar10", "--checkpoint", checkpoint, "--steps", steps,
                    "--eval-examples", eval_examples, "--eval-batch", 2 if trace else 8])
    if export:
        command.extend(["--stablehlo", remote / f"{label}.mlir"])
    if trace:
        command.append("--profile-dispatches")
    command.extend(extra_flags)
    mem_before = shell("cat", "/proc/meminfo") if probe else None
    print(f"Run {label} at {before['celsius']['CPU']:.1f} C", flush=True)
    log = folder / f"{label}.log"
    with log.open("w", encoding="utf-8") as out:
        process = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, command))], stdout=out,
                                 stderr=subprocess.STDOUT, timeout=1200)
    text = log.read_text(encoding="utf-8", errors="replace")
    records = lines_with(text, "VISION_RESULT ")
    allocator = lines_with(text, "MALI_ALLOCATOR_STATS ")
    if process.returncode or len(records) != 1 or (platform == "mali" and not any(allocator)):
        failure = {"label": label, "case": case, "steps": steps, "batch": batch, "returncode": process.returncode,
                   "thermal_before": before, "thermal_after": thermal(), "allocator_records": allocator,
                   "meminfo_before": mem_before, "meminfo_after": shell("cat", "/proc/meminfo"),
                   "log_tail": text.splitlines()[-45:]}
        write_json(folder / f"{label}-failure.json", failure)
        if probe:
            return failure
        raise RuntimeError(f"Trial failed, see {log}")
    row, = records
    row.update(label=label, case=case, thermal_before=before, thermal_after=thermal(),
               iree_allocator=next((r for r in allocator if r), None))
    if probe:
        row.update(meminfo_before=mem_before, meminfo_after=shell("cat", "/proc/meminfo"))
    if steps == 24:
        adb("pull", checkpoint, folder / f"{label}.npy")
    if export:
        adb("pull", remote / f"{label}.mlir", folder / f"{label}.mlir")
    write_json(result, row)
    print(f"{label}: {row['train_s']:.2f} s, {row['examples_per_s']:.2f} img/s", flush=True)
    return row


def check(args, candidate, reference):
    for key in ("batch", "steps", "seed", "learning_rate", "training_indices_sha256", "validation_indices_sha256"):
        assert candidate[key] == reference[key], key
    x, y = (np.load(args.scratch / f"{r['label']}.npy", allow_pickle=False).astype(np.float64) for r in (candidate, reference))
    dx = x - y
    numerator, denominator = float(dx @ dx), float(y @ y)
    l2 = (numerator / denominator) ** 0.5
    loss = np.asarray(candidate["training_loss"])
    expected = np.asarray(reference["training_loss"])
    return {"reference": reference["label"], "max_abs_loss_difference": float(np.max(np.abs(loss - expected))),
            "checkpoint_difference_squared_sum": numerator, "checkpoint_reference_squared_sum": denominator,
            "checkpoint_relative_l2": l2,
            "pass": bool(np.allclose(loss, expected, atol=LOSS_ATOL, rtol=LOSS_RTOL) and l2 <= WEIGHT_RELATIVE_L2)}


def capacity(args):
    probes = []
    for batch in (64, 48, 32):
        for precision in ("fp32", "mixed"):
            legacy = args.scratch / f"capacity-b{batch}-{precision}.json"
            if legacy.exists():
                row = json.loads(legacy.read_text(encoding="utf-8"))
                if row["error"] is None:
                    row.update(json.loads((args.scratch / f"tiny-vit-b{batch}-mali-{precision}-r0.json").read_text(encoding="utf-8")))
                row.update(batch=batch, case=f"mali-{precision}")
            else:
                row = run(args, batch, 24, f"mali-{precision}", f"capacity-b{batch}-mali-{precision}", probe=True)
            probes.append(row)
            write_json(HERE / "capacity.json", probes)
        if all("train_s" in row for row in probes[-2:]):
            return batch
        for row in probes[-2:]:
            if "train_s" in row:
                continue
            evidence = json.dumps(row).lower()
            if not any(s in evidence for s in ("out of memory", "out_of", "resource_exhausted", "killed", "137", "-9", "bad_alloc")):
                raise RuntimeError(f"Capacity failure was not diagnosed as memory exhaustion: {row['case']} b{batch}")
    raise RuntimeError("No common capacity for both Mali precisions")


def record(rows, controls, rejected, manifest, numeric):
    summary = []
    for batch, runs in rows.items():
        if len(runs) != 12:
            continue
        medians = {case: median(r["examples_per_s"] for r in runs if r["case"] == case) for case in CASES}
        best = {}
        for device in ("cpu", "mali"):
            eligible = [k for k in medians if k.startswith(device) and all(c["pass"] for c in numeric[batch][k]["checks"].values())]
            best[device] = max(eligible, key=medians.__getitem__, default=None)
        summary.append({"batch": batch, "steps": runs[0]["steps"], "medians_images_per_s": medians, "best": best,
                        "mali_over_cpu": medians[best["mali"]] / medians[best["cpu"]] if all(best.values()) else None})
    write_json(HERE / "sweep-results.json", {"manifest": manifest, "timed": rows, "controls": controls,
                                             "rejected_short_windows": rejected, "numerical_24_steps": numeric,
                                             "summary": summary})


def sweep(args):
    phone = args.phone_dir
    args.scratch.mkdir(parents=True, exist_ok=True)
    shell("mkdir", "-p", phone / "vit-sweep")
    for name in PHONE_FILES:
        adb("push", BENCH / name, phone / name)
    cap = capacity(args)
    batches = [b for b in INITIAL_STEPS if b <= cap and (b != 48 or cap == 48)]
    manifest = {"android_fingerprint": shell("getprop", "ro.build.fingerprint").strip(),
                "battery_before": shell("dumpsys", "battery").splitlines(), "start_celsius_cap": MAX_START,
                "min_cooldown_s": COOLDOWN, "min_window_s": MIN_SECONDS, "repeats": 3, "batches": batches,
                "loss_atol": LOSS_ATOL, "loss_rtol": LOSS_RTOL, "checkpoint_relative_l2": WEIGHT_RELATIVE_L2,
                "dataset": json.loads(shell("cat", phone / "cifar10/source.json")),
                "phone_sha256": shell("sha256sum", phone / "pjrt/mali_worker", phone / "trace-pjrt/mali_worker",
                                       phone / "site-packages/iree/compiler/_mlir_libs/libIREECompiler.so").splitlines(),
                "source_sha256": {name: hashlib.sha256((BENCH / name).read_bytes()).hexdigest() for name in PHONE_FILES}}
    rows, controls, rejected, numeric = {b: [] for b in batches}, [], [], {}
    for repeat in range(1, 4):
        controls.append(run(args, 8, 180, "cpu-fp32", f"control-r{repeat}"))
        order = batches[repeat - 1:] + batches[:repeat - 1]
        for batch in order:
            offset = (repeat - 1 + batches.index(batch)) % len(CASES)
            step_count = rows[batch][0]["steps"] if rows[batch] else INITIAL_STEPS[batch]
            trials = []
            for case in CASES[offset:] + CASES[:offset]:
                row = run(args, batch, step_count, case, f"timed-b{batch}-s{step_count}-{case}-r{repeat}")
                trials.append(row)
                if row["train_s"] < MIN_SECONDS:
                    rejected.append({"batch": batch, "steps": step_count, "trials": rows[batch] + trials})
                    rows[batch] = retry_batch(args, batch, step_count, repeat, batches, rejected)
                    break
            else:
                rows[batch].extend(trials)
            if repeat == 3:
                checks = {case: run(args, batch, 24, case, f"check-b{batch}-{case}", export=case.startswith("mali"))
                          for case in CASES}
                for case, candidate in checks.items():
                    candidate["checks"] = {"cpu_fp32": check(args, candidate, checks["cpu-fp32"]),
                                           "cpu_same_precision": check(args, candidate, checks[f"cpu-{candidate['precision']}"])}
                numeric[batch] = checks
            record(rows, controls, rejected, manifest, numeric)
    manifest["battery_after"] = shell("dumpsys", "battery").splitlines()
    record(rows, controls, rejected, manifest, numeric)


def retry_batch(args, batch, steps, through, batches, rejected):
    while True:
        steps = (3 * steps + 1) // 2
        reruns = []
        for repeat in range(1, through + 1):
            offset = (repeat - 1 + batches.index(batch)) % len(CASES)
            for case in CASES[offset:] + CASES[:offset]:
                r = run(args, batch, steps, case, f"timed-b{batch}-s{steps}-{case}-r{repeat}")
                reruns.append(r)
                if r["train_s"] < MIN_SECONDS:
                    break
            if reruns[-1]["train_s"] < MIN_SECONDS:
                break
        if len(reruns) == through * len(CASES) and all(r["train_s"] >= MIN_SECONDS for r in reruns):
            return reruns
        rejected.append({"batch": batch, "steps": steps, "trials": reruns})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    sweep(args)


if __name__ == "__main__":
    main()
