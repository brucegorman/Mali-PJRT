"""Issue 2 follow-up: Mali Tiny ViT mixed sampler OFF vs ON ABBA (batches 2, 16, 64; >= 5 ABBA pairs per batch)."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import shlex
from statistics import median
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
BENCH = CAMPAIGN.parents[2]
ROOT = CAMPAIGN.parents[3]

sys.path.insert(0, str(BENCH))
from run_vision_y36m import adb, shell, write_json

sys.path.insert(0, str(CAMPAIGN))
from abba_stats import update_intervals
from campaign_control import init_campaign_device_state, run_controlled_attempt

COOLDOWN = 20
MAX_START_C = 38
MIN_SECONDS = 10.0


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
            bins.append({"gpu_mhz": r["gpu_active_cycles"] / bin_dt / 1e6})
    active_mhz = sorted(b["gpu_mhz"] for b in bins if b["gpu_mhz"] >= 100.0)
    return {
        "window_boot_s": dt,
        "gpu_active_cycles": gpu_cycles,
        "core_active_cycles": core_cycles,
        "effective_gpu_mhz_over_window": gpu_cycles / dt / 1e6,
        "active_bin_mhz_median": median(active_mhz) if active_mhz else None,
        "fma_util_pct_core_weighted": (
            sum(r["fma_util_pct"] * r["core_active_cycles"] for r in segment) / core_cycles if core_cycles else None
        ),
    }


def run_one(phone_dir, remote, raw_dir, batch, steps, sampler_on, tag, *, resume=False):
    mode = "sampler_on" if sampler_on else "sampler_off"
    label = f"issue2-vit-b{batch}-s{steps}-{mode}-{tag}"
    saved = raw_dir / f"{label}.json"
    if resume and saved.exists():
        row = json.loads(saved.read_text(encoding="utf-8"))
        print(f"  [RESUME] {label}: loaded from {saved.name}", flush=True)
        return row

    def execute_fn(lbl, before_bundle):
        log_path = raw_dir / f"{lbl}.log"
        csv_local = raw_dir / f"{lbl}-counters.csv"
        remote_ckpt = remote / f"{lbl}.npy"
        remote_csv = remote / f"{lbl}-counters.csv"
        cmd = [
            "env", "MALI_ALLOCATOR_STATS=1", "MALI_IREE_TUNING_SPEC=",
            "sh", phone_dir / "pjrt/run_on_phone.sh",
            "--python", remote / "campaign_vision_trial.py",
            "--model", "tiny-vit", "--platform", "mali", "--precision", "mixed",
            "--data", phone_dir / "cifar10", "--checkpoint", remote_ckpt,
            "--batch", str(batch), "--steps", str(steps),
            "--bg-monitor", "--bg-interval-s", "1.0",
        ]
        if sampler_on:
            cmd.extend(["--sampler", phone_dir / "vit-frequency/gpu_freq_sampler",
                        "--counters-out", remote_csv, "--interval-ms", "100"])

        before = before_bundle["thermal_before"]
        print(
            f"RUN {lbl} at GPU={before['celsius']['GPU']:.2f}C pre_bg={before_bundle['bg_before']['proc_stat_cpu_pct']:.1f}%",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if proc.returncode == 255:
            raise subprocess.CalledProcessError(255, cmd, output=text[-500:])
        if proc.returncode != 0:
            raise RuntimeError(f"{lbl} failed: {text[-1200:]}")
        row = json.loads(next(l for l in text.splitlines() if l.startswith("VISION_RESULT ")).removeprefix("VISION_RESULT "))
        assert row["train_s"] >= MIN_SECONDS
        row.update(label=lbl, sampler_on=sampler_on, mode=mode, tag=tag)
        if sampler_on:
            adb("pull", remote_csv, csv_local)
            counters = slice_window(parse_csv_rows(csv_local), "train_start", "train_end")
            row["counters"] = counters
            row["effective_gpu_mhz_over_train_s"] = counters["gpu_active_cycles"] / row["train_s"] / 1e6
        return row

    for attempt in range(3):
        try:
            row = run_controlled_attempt(raw_dir, label, execute_fn, cooldown=COOLDOWN, max_start_c=MAX_START_C, allow_anomaly_retry=True)
            break
        except subprocess.CalledProcessError as exc:
            if attempt == 2:
                raise
            print(f"  [ADB RETRY {attempt + 1}/2] {label}: {exc}; waiting for device...", flush=True)
            subprocess.run(["adb", "wait-for-device"], timeout=60)
            subprocess.run(["adb", "shell", "pkill -f campaign_ || true; pkill -f mali_worker || true; pkill -f gpu_freq_sampler || true"], check=False, timeout=20)
            time.sleep(5)
    freq_s = f", active_Mcycles/s={row['effective_gpu_mhz_over_train_s']:.1f}" if sampler_on else ""
    bg_s = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%"
    print(f"  {label}: {row['train_s']:.3f}s, {row['examples_per_s']:.2f} img/s{freq_s}{bg_s}, GPU->{row['thermal_after']['celsius']['GPU']:.2f}C", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--abba-pairs", type=int, default=5)
    parser.add_argument("--resume", action="store_true", help="Reuse completed raw/<label>.json files if present.")
    args = parser.parse_args()

    init_campaign_device_state()
    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote = args.phone_dir / "campaign-c"
    shell("mkdir", "-p", remote)
    adb("push", CAMPAIGN / "campaign_vision_trial.py", remote / "campaign_vision_trial.py")

    batches = [(2, 700), (16, 225), (64, 125)]
    results = {}
    for batch, steps in batches:
        trials = []
        seq = (False, True, True, False)  # off, on, on, off
        for pair in range(1, args.abba_pairs + 1):
            for pos, s_on in enumerate(seq, 1):
                row = run_one(args.phone_dir, remote, raw_dir, batch, steps, s_on, f"p{pair}i{pos}", resume=args.resume)
                row["pair"] = pair
                row["pos_in_abba"] = pos
                trials.append(row)

        off_vals = [t["examples_per_s"] for t in trials if not t["sampler_on"]]
        on_vals = [t["examples_per_s"] for t in trials if t["sampler_on"]]
        off_med, on_med = median(off_vals), median(on_vals)

        pair_diffs = []
        pair_ratios = []
        for pair in range(1, args.abba_pairs + 1):
            po = [t["examples_per_s"] for t in trials if t["pair"] == pair and not t["sampler_on"]]
            pn = [t["examples_per_s"] for t in trials if t["pair"] == pair and t["sampler_on"]]
            pair_diffs.append(float(np.mean(pn) - np.mean(po)))
            pair_ratios.append(float(np.mean(pn) / np.mean(po)))

        on_freqs = [t["effective_gpu_mhz_over_train_s"] for t in trials if t["sampler_on"]]
        results[str(batch)] = {
            "batch": batch,
            "steps": steps,
            "abba_pairs": args.abba_pairs,
            "off_img_per_s": off_vals,
            "on_img_per_s": on_vals,
            "off_median_img_per_s": off_med,
            "off_min_max": [float(min(off_vals)), float(max(off_vals))],
            "on_median_img_per_s": on_med,
            "on_min_max": [float(min(on_vals)), float(max(on_vals))],
            "on_active_cycle_rate_mcycles_per_s": on_freqs,
            "on_active_cycle_rate_mcycles_per_s_median": float(median(on_freqs)),
            "comparison": {
                "median_diff_on_minus_off": on_med - off_med,
                "median_ratio_on_over_off": on_med / off_med,
            },
            "paired_abba_diff_mean": float(np.mean(pair_diffs)),
            "paired_abba_ratios": pair_ratios,
            "trials": trials,
        }
        update_intervals(results[str(batch)], "sampler_on", False, True, "on")

    out = {"issue": 2, "abba_pairs": args.abba_pairs, "batches": results}
    write_json(HERE / "issue2_sampler_abba_results.json", out)
    print("ISSUE 2 SUMMARY:", json.dumps({b: {k: v for k, v in info.items() if k != "trials"} for b, info in results.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
