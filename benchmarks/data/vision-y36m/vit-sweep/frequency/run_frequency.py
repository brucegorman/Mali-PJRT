"""Run GPU_ACTIVE frequency calibration, ViT batch 64/16 repeats, and 1 KiB N=400 microbenchmarks."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import shlex
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SWEEP_DIR = HERE.parent
BENCH = HERE.parents[3]
ROOT = HERE.parents[4]

sys.path.insert(0, str(BENCH))
from run_vision_y36m import adb, shell, thermal, wait_cool, write_json

sys.path.insert(0, str(HERE))
from build_sampler import build as build_sampler


COOLDOWN = 20
MAX_START_C = 38


def parse_csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [
            {
                "kind": row["kind"],
                "label": row["label"],
                "boot_s": float(row["boot_s"]),
                "gpu_active_cycles": int(row["gpu_active_cycles"]),
                "core_active_cycles": int(row["core_active_cycles"]),
                "fma_util_pct": float(row["fma_util_pct"]),
            }
            for row in csv.DictReader(f)
        ]


def slice_window(rows, start_label, end_label):
    start_idx = next(i for i, r in enumerate(rows) if r["kind"] == "MARK" and r["label"] == start_label)
    end_idx = next(i for i, r in enumerate(rows) if r["kind"] == "MARK" and r["label"] == end_label)
    assert end_idx > start_idx
    segment = rows[start_idx + 1 : end_idx + 1]
    t0 = rows[start_idx]["boot_s"]
    t1 = rows[end_idx]["boot_s"]
    dt = t1 - t0
    gpu_cycles = sum(r["gpu_active_cycles"] for r in segment)
    core_cycles = sum(r["core_active_cycles"] for r in segment)
    bins = []
    prev_t = t0
    for r in segment:
        bin_dt = r["boot_s"] - prev_t
        prev_t = r["boot_s"]
        if bin_dt > 0 and r["kind"] == "BIN":
            bins.append(
                {
                    "dt_s": bin_dt,
                    "gpu_active_cycles": r["gpu_active_cycles"],
                    "core_active_cycles": r["core_active_cycles"],
                    "gpu_mhz": r["gpu_active_cycles"] / bin_dt / 1e6,
                    "fma_util_pct": r["fma_util_pct"],
                }
            )
    active_mhz = sorted(b["gpu_mhz"] for b in bins if b["gpu_mhz"] >= 100.0)
    return {
        "window_boot_s": dt,
        "gpu_active_cycles": gpu_cycles,
        "core_active_cycles": core_cycles,
        "effective_gpu_mhz_over_window": gpu_cycles / dt / 1e6,
        "effective_core_mhz_over_window": core_cycles / dt / 1e6,
        "bin_count": len(bins),
        "active_bin_count": len(active_mhz),
        "active_bin_mhz_median": statistics.median(active_mhz) if active_mhz else None,
        "active_bin_mhz_p90": active_mhz[int(0.9 * (len(active_mhz) - 1))] if active_mhz else None,
        "active_bin_mhz_max": max(active_mhz) if active_mhz else None,
        "core_over_gpu_ratio": core_cycles / gpu_cycles if gpu_cycles else None,
        "fma_util_pct_core_weighted": (
            sum(r["fma_util_pct"] * r["core_active_cycles"] for r in segment) / core_cycles if core_cycles else None
        ),
    }


def stage(phone_dir):
    binary = build_sampler()
    remote = phone_dir / "vit-frequency"
    shell("mkdir", "-p", remote, phone_dir / "tmp")
    adb("push", binary, remote / "gpu_freq_sampler")
    shell("chmod", "+x", remote / "gpu_freq_sampler")
    for name in ("calib_device.py", "vit_freq_trial.py", "micro_freq_device.py"):
        adb("push", HERE / name, remote / name)
    return remote


def run_calib(phone_dir, remote, raw_dir):
    out_json = HERE / "calibration.json"
    csv_local = raw_dir / "calib_counters.csv"
    log_local = raw_dir / "calib.log"
    if out_json.exists() and csv_local.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    before = wait_cool(COOLDOWN, MAX_START_C)
    remote_csv = remote / "calib_counters.csv"
    cmd = [
        "env",
        "MALI_IREE_TUNING_SPEC=",
        "sh",
        phone_dir / "pjrt/run_on_phone.sh",
        "--python",
        remote / "calib_device.py",
        "--sampler",
        remote / "gpu_freq_sampler",
        "--counters-out",
        remote_csv,
        "--iters",
        "160",
        "--interval-ms",
        "100",
    ]
    print(f"Running calibration at CPU={before['celsius']['CPU']:.2f} C, GPU={before['celsius']['GPU']:.2f} C", flush=True)
    with log_local.open("w", encoding="utf-8") as log:
        proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"Calibration failed, see {log_local}")
    after = thermal()
    adb("pull", remote_csv, csv_local)
    text = log_local.read_text(encoding="utf-8", errors="replace")
    calib_line = next(line for line in text.splitlines() if line.startswith("CALIB_RESULT "))
    calib = json.loads(calib_line.removeprefix("CALIB_RESULT "))
    rows = parse_csv_rows(csv_local)
    counters = slice_window(rows, "calib_start", "calib_end")
    payload = {
        "thermal_before": before,
        "thermal_after": after,
        **calib,
        "counters": counters,
        "effective_gpu_mhz_over_wall": counters["gpu_active_cycles"] / calib["wall_s"] / 1e6,
    }
    write_json(out_json, payload)
    print(
        f"Calibration: wall_s={calib['wall_s']:.3f}, eff_MHz={payload['effective_gpu_mhz_over_wall']:.2f}, "
        f"active_bin_median_MHz={counters['active_bin_mhz_median']:.2f}",
        flush=True,
    )
    return payload


def run_vit_batch(phone_dir, remote, raw_dir, batch, steps, repeats):
    out_json = HERE / f"vit_b{batch}.json"
    trials = []
    for r in range(1, repeats + 1):
        label = f"vit-b{batch}-r{r}"
        trial_json = raw_dir / f"{label}.json"
        csv_local = raw_dir / f"{label}-counters.csv"
        log_local = raw_dir / f"{label}.log"
        if trial_json.exists() and csv_local.exists():
            trials.append(json.loads(trial_json.read_text(encoding="utf-8")))
            continue
        before = wait_cool(COOLDOWN, MAX_START_C)
        remote_csv = remote / f"{label}-counters.csv"
        remote_ckpt = remote / f"{label}.npy"
        cmd = [
            "env",
            "MALI_ALLOCATOR_STATS=1",
            "MALI_IREE_TUNING_SPEC=",
            "sh",
            phone_dir / "pjrt/run_on_phone.sh",
            "--python",
            remote / "vit_freq_trial.py",
            "--data",
            phone_dir / "cifar10",
            "--checkpoint",
            remote_ckpt,
            "--batch",
            str(batch),
            "--steps",
            str(steps),
            "--sampler",
            remote / "gpu_freq_sampler",
            "--counters-out",
            remote_csv,
            "--interval-ms",
            "100",
        ]
        print(f"Running {label} at CPU={before['celsius']['CPU']:.2f} C, GPU={before['celsius']['GPU']:.2f} C", flush=True)
        with log_local.open("w", encoding="utf-8") as log:
            proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        text = log_local.read_text(encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"Trial {label} failed (rc={proc.returncode}), see {log_local}")
        after = thermal()
        adb("pull", remote_csv, csv_local)
        records = [json.loads(line.removeprefix("VISION_RESULT ")) for line in text.splitlines() if line.startswith("VISION_RESULT ")]
        alloc = [json.loads(line.removeprefix("MALI_ALLOCATOR_STATS ")) for line in text.splitlines() if line.startswith("MALI_ALLOCATOR_STATS ")]
        assert len(records) == 1
        row = records[0]
        assert row["train_s"] >= 10.0, f"Window too short: {row['train_s']}"
        rows = parse_csv_rows(csv_local)
        counters = slice_window(rows, "train_start", "train_end")
        warmup_counters = slice_window(rows, "warmup_start", "train_start")
        row.update(
            label=label,
            round=r,
            thermal_before=before,
            thermal_after=after,
            iree_allocator=next((a for a in alloc if a), None),
            counters=counters,
            warmup_counters=warmup_counters,
            effective_gpu_mhz_over_train_s=counters["gpu_active_cycles"] / row["train_s"] / 1e6,
        )
        write_json(trial_json, row)
        trials.append(row)
        print(
            f"{label}: train_s={row['train_s']:.3f}, img/s={row['examples_per_s']:.2f}, "
            f"eff_MHz={row['effective_gpu_mhz_over_train_s']:.2f}, "
            f"active_bin_med={counters['active_bin_mhz_median']:.2f}, "
            f"GPU_T={before['celsius']['GPU']:.2f}->{after['celsius']['GPU']:.2f}",
            flush=True,
        )
    summary = {
        "batch": batch,
        "steps": steps,
        "repeats": repeats,
        "precision": "mixed",
        "vit_pack_dx": False,
        "trials": trials,
    }
    write_json(out_json, summary)
    return summary


def run_micro(phone_dir, remote, raw_dir, *, n=400, repeats=12, interval_ms=0, suffix=""):
    out_json = HERE / f"micro_n{n}{suffix}.json"
    csv_local = raw_dir / f"micro_n{n}{suffix}_counters.csv"
    log_local = raw_dir / f"micro_n{n}{suffix}.log"
    if out_json.exists() and csv_local.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    before = wait_cool(COOLDOWN, MAX_START_C)
    remote_csv = remote / f"micro_n{n}{suffix}_counters.csv"
    cmd = [
        "sh",
        phone_dir / "followup-pjrt/run_on_phone.sh",
        "--script",
        remote / "micro_freq_device.py",
        phone_dir,
        str(n),
        str(repeats),
        str(interval_ms),
        remote_csv,
    ]
    print(f"Running micro n={n} interval={interval_ms}ms at GPU={before['celsius']['GPU']:.2f} C", flush=True)
    with log_local.open("w", encoding="utf-8") as log:
        proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"Microbenchmark failed, see {log_local}")
    after = thermal()
    adb("pull", remote_csv, csv_local)
    text = log_local.read_text(encoding="utf-8", errors="replace")
    samples = [json.loads(line.removeprefix("CHAIN_SAMPLE ")) for line in text.splitlines() if line.startswith("CHAIN_SAMPLE ")]
    rows = parse_csv_rows(csv_local)
    for s in samples:
        tag = s["tag"]
        c = slice_window(rows, f"{tag}_begin", f"{tag}_end")
        wall_s = s["wall_ns"] * 1e-9
        s["counters"] = c
        s["effective_gpu_mhz_over_wall"] = c["gpu_active_cycles"] / wall_s / 1e6
        if s["gpu_ns"]:
            s["effective_gpu_mhz_over_gpu_ns"] = c["gpu_active_cycles"] / (s["gpu_ns"][0] * 1e-9) / 1e6
        else:
            s["effective_gpu_mhz_over_gpu_ns"] = None
    payload = {
        "n": n,
        "elements": 256,
        "repeats_per_mode": repeats,
        "interval_ms": interval_ms,
        "thermal_before": before,
        "thermal_after": after,
        "samples": samples,
    }
    write_json(out_json, payload)
    for mode in ("off", "whole"):
        ms = [s for s in samples if s["mode"] == mode]
        print(
            f"micro{suffix} {mode}: wall_med={statistics.median(s['wall_ns']/1e6 for s in ms):.3f}ms, "
            f"cycles_med={statistics.median(s['counters']['gpu_active_cycles'] for s in ms):.0f}, "
            f"eff_wall_MHz_med={statistics.median(s['effective_gpu_mhz_over_wall'] for s in ms):.2f}",
            flush=True,
        )
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--only", choices=("all", "calib", "vit", "micro"), default="all")
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()

    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote = stage(args.phone_dir)

    if args.only in ("all", "calib"):
        run_calib(args.phone_dir, remote, raw_dir)
    if args.only in ("all", "vit"):
        run_vit_batch(args.phone_dir, remote, raw_dir, 64, 125, args.repeats)
        run_vit_batch(args.phone_dir, remote, raw_dir, 16, 225, args.repeats)
    if args.only in ("all", "micro"):
        run_micro(args.phone_dir, remote, raw_dir, n=400, repeats=12, interval_ms=0, suffix="")
        run_micro(args.phone_dir, remote, raw_dir, n=400, repeats=4, interval_ms=2, suffix="_trace")


if __name__ == "__main__":
    main()
