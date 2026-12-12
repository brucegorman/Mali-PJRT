"""Study A of Campaign C: Tiny ViT mixed unpacked off vs whole Vulkan timestamps (ABBA x 5+ pairs)."""

import argparse
import json
from pathlib import Path, PurePosixPath
import random
import shlex
from statistics import median
import subprocess
import sys

import numpy as np

BENCH = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(BENCH))
from run_vision_y36m import adb, shell, write_json

sys.path.insert(0, str(HERE))
from abba_stats import update_intervals
from campaign_control import init_campaign_device_state, run_controlled_attempt

COOLDOWN = 20
MAX_START_C = 38
MIN_SECONDS = 10.0


def parse_whole_samples(text):
    samples = []
    cur = None
    for line in text.splitlines():
        if line.startswith("RESNET_BEGIN "):
            cur = {"step": int(line.split()[1]), "gpu_ns": []}
        elif cur is not None:
            if line.startswith(("MALI_TIMESTAMPS_ERROR", "MALI_BRACKET_COUNT_ERROR")):
                raise RuntimeError(line)
            if line.startswith("MALI_WHOLE "):
                cur["gpu_ns"].append(int(line.split()[1]))
            if line.startswith("RESNET_END "):
                _, idx, ns = line.split()
                assert cur["step"] == int(idx)
                cur["wall_ns"] = int(ns)
                samples.append(cur)
                cur = None
    return samples


def run_one(phone_dir, remote, raw_dir, batch, steps, mode, tag):
    label = f"studyA-vit-b{batch}-s{steps}-{mode}-{tag}"

    def execute_fn(lbl, before_bundle):
        log_path = raw_dir / f"{lbl}.log"
        flags = ["MALI_IREE_TUNING_SPEC=", "MALI_ALLOCATOR_STATS=1"]
        if mode == "whole":
            flags.extend(["MALI_VULKAN_TIMESTAMPS=whole", "MALI_WHOLE_COMMAND_BUFFERS=1"])
        remote_ckpt = remote / f"{lbl}.npy"
        cmd = [
            "env", *flags, "sh", phone_dir / "followup-pjrt/run_on_phone.sh",
            "--python", remote / "campaign_vision_trial.py",
            "--model", "tiny-vit", "--platform", "mali", "--precision", "mixed",
            "--data", phone_dir / "cifar10", "--checkpoint", remote_ckpt,
            "--batch", str(batch), "--steps", str(steps),
            "--eval-examples", "8", "--eval-batch", "8", "--profile-dispatches",
            "--bg-monitor", "--bg-interval-s", "1.0",
        ]
        before = before_bundle["thermal_before"]
        print(
            f"RUN {lbl} at GPU={before['celsius']['GPU']:.2f}C pre_bg={before_bundle['bg_before']['proc_stat_cpu_pct']:.1f}%",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"{lbl} failed: {text[-1200:]}")
        row = json.loads(next(l for l in text.splitlines() if l.startswith("VISION_RESULT ")).removeprefix("VISION_RESULT "))
        assert row["train_s"] >= MIN_SECONDS, f"Window too short: {row['train_s']}"
        samples = parse_whole_samples(text)
        if mode == "whole":
            assert len(samples) == steps and all(len(s["gpu_ns"]) == 1 for s in samples)
            step_gpu_ms = [s["gpu_ns"][0] / 1e6 for s in samples]
            step_wall_ms = [s["wall_ns"] / 1e6 for s in samples]
            row["whole_gpu_ms_median"] = median(step_gpu_ms)
            row["whole_wall_ms_median"] = median(step_wall_ms)
            row["whole_gpu_total_s"] = sum(s["gpu_ns"][0] for s in samples) / 1e9
        else:
            step_wall_ms = [s["wall_ns"] / 1e6 for s in samples]
            row["off_wall_ms_median"] = median(step_wall_ms)
        row.update(label=lbl, mode=mode, tag=tag)
        return row

    row = run_controlled_attempt(raw_dir, label, execute_fn, cooldown=COOLDOWN, max_start_c=MAX_START_C, allow_anomaly_retry=True)
    bg_s = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%"
    print(f"  {label}: {row['train_s']:.3f}s, {row['examples_per_s']:.2f} img/s{bg_s}, GPU->{row['thermal_after']['celsius']['GPU']:.2f}C", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--abba-pairs", type=int, default=5)
    args = parser.parse_args()

    init_campaign_device_state()
    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote = args.phone_dir / "campaign-c"
    shell("mkdir", "-p", remote)
    adb("push", HERE / "campaign_vision_trial.py", remote / "campaign_vision_trial.py")

    batches = [(16, 225), (64, 125)]
    results = {}
    for batch, steps in batches:
        trials = []
        seq = ("off", "whole", "whole", "off")
        for pair in range(1, args.abba_pairs + 1):
            for pos, mode in enumerate(seq, 1):
                tag = f"p{pair}i{pos}"
                row = run_one(args.phone_dir, remote, raw_dir, batch, steps, mode, tag)
                row["pair"] = pair
                row["pos_in_abba"] = pos
                trials.append(row)

        off_vals = [t["examples_per_s"] for t in trials if t["mode"] == "off"]
        whole_vals = [t["examples_per_s"] for t in trials if t["mode"] == "whole"]
        off_med, whole_med = median(off_vals), median(whole_vals)
        # Paired ABBA pair mean comparisons (within each ABBA quartet, compare pair mean whole vs off)
        pair_diffs = []
        pair_ratios = []
        for pair in range(1, args.abba_pairs + 1):
            po = [t["examples_per_s"] for t in trials if t["pair"] == pair and t["mode"] == "off"]
            pw = [t["examples_per_s"] for t in trials if t["pair"] == pair and t["mode"] == "whole"]
            pair_diffs.append(float(np.mean(pw) - np.mean(po)))
            pair_ratios.append(float(np.mean(pw) / np.mean(po)))
        results[str(batch)] = {
            "batch": batch,
            "steps": steps,
            "abba_pairs": args.abba_pairs,
            "off_n": len(off_vals),
            "whole_n": len(whole_vals),
            "off_img_per_s": off_vals,
            "whole_img_per_s": whole_vals,
            "off_median_img_per_s": off_med,
            "whole_median_img_per_s": whole_med,
            "comparison": {
                "median_diff_img_per_s": whole_med - off_med,
                "median_ratio_whole_over_off": whole_med / off_med,
            },
            "paired_abba_quartet_diff_mean": float(np.mean(pair_diffs)),
            "paired_abba_quartet_diff_min_max": [float(min(pair_diffs)), float(max(pair_diffs))],
            "paired_abba_quartet_ratios": pair_ratios,
            "trials": trials,
        }
        update_intervals(results[str(batch)], "mode", "off", "whole", "whole")

    # Include Round 8 followup reference medians
    followup_dir = HERE.parent / "vit-sweep/followup"
    ref_r8 = {}
    for b in (16, 64):
        ref_off = [json.loads((followup_dir / f"b{b}-mixed-base-off-r{i}.json").read_text(encoding="utf-8"))["result"]["examples_per_s"] for i in (1, 4)]
        ref_whole = [json.loads((followup_dir / f"b{b}-mixed-base-whole-r{i}.json").read_text(encoding="utf-8"))["result"]["examples_per_s"] for i in (2, 3)]
        ref_r8[str(b)] = {
            "off_img_per_s": ref_off,
            "whole_img_per_s": ref_whole,
            "off_median": median(ref_off),
            "whole_median": median(ref_whole),
        }

    out = {"study": "A_off_vs_whole", "worker": "followup-pjrt", "round8_reference": ref_r8, "batches": results}
    write_json(HERE / "study_a_results.json", out)
    print("STUDY A SUMMARY:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "trials"} for k, v in results.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
