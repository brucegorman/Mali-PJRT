"""Issue 1 follow-up: find fastest CPU config per model (default, pin-2big, pin-2big2lit) + Mali drift references."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import shlex
from statistics import median
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
BENCH = CAMPAIGN.parents[2]
ROOT = CAMPAIGN.parents[3]

sys.path.insert(0, str(BENCH))
from run_vision_y36m import adb, shell, write_json

sys.path.insert(0, str(CAMPAIGN))
from campaign_control import init_campaign_device_state, run_controlled_attempt

COOLDOWN = 20
MAX_START_C = 38
MIN_SECONDS = 10.0

CPU_MODES = (
    ("default", [], []),
    ("pin-2big", [], ["taskset", "c0"]),
    ("pin-2big2lit", [], ["taskset", "f0"]),  # 2x Cortex-A76 (cpu6-7) + 2x Cortex-A55 (cpu4-5)
)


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
            bins.append({
                "dt_s": bin_dt,
                "gpu_active_cycles": r["gpu_active_cycles"],
                "core_active_cycles": r["core_active_cycles"],
                "gpu_mhz": r["gpu_active_cycles"] / bin_dt / 1e6,
                "fma_util_pct": r["fma_util_pct"],
            })
    active_mhz = sorted(b["gpu_mhz"] for b in bins if b["gpu_mhz"] >= 100.0)
    return {
        "window_boot_s": dt,
        "gpu_active_cycles": gpu_cycles,
        "core_active_cycles": core_cycles,
        "effective_gpu_mhz_over_window": gpu_cycles / dt / 1e6,
        "effective_core_mhz_over_window": core_cycles / dt / 1e6,
        "bin_count": len(bins),
        "active_bin_count": len(active_mhz),
        "active_bin_mhz_median": median(active_mhz) if active_mhz else None,
        "active_bin_mhz_max": max(active_mhz) if active_mhz else None,
        "core_over_gpu_ratio": core_cycles / gpu_cycles if gpu_cycles else None,
        "fma_util_pct_core_weighted": (
            sum(r["fma_util_pct"] * r["core_active_cycles"] for r in segment) / core_cycles if core_cycles else None
        ),
    }


def run_controlled_safe(raw_dir, label, execute_fn, *, resume=False):
    saved = raw_dir / f"{label}.json"
    if resume and saved.exists():
        row = json.loads(saved.read_text(encoding="utf-8"))
        print(f"  [RESUME] {label}: loaded from {saved.name}", flush=True)
        return row
    for attempt in range(3):
        try:
            return run_controlled_attempt(
                raw_dir, label, execute_fn, cooldown=COOLDOWN, max_start_c=MAX_START_C, allow_anomaly_retry=True
            )
        except subprocess.CalledProcessError as exc:
            if attempt == 2:
                raise
            print(f"  [ADB RETRY {attempt + 1}/2] {label}: {exc}; waiting for device...", flush=True)
            subprocess.run(["adb", "wait-for-device"], timeout=60)
            subprocess.run(["adb", "shell", "pkill -f campaign_ || true; pkill -f mali_worker || true; pkill -f gpu_freq_sampler || true"], check=False, timeout=20)
            time.sleep(5)


def run_vision(phone_dir, remote, raw_dir, label, *, model, batch, steps, platform, precision,
               cpu_env=(), cpu_prefix=(), resnet_im2col=False, resnet_pad_stem=False,
               split_standard="false", use_sampler=False, resume=False):
    with_sampler = use_sampler and platform == "mali"

    def execute_fn(lbl, before_bundle):
        log_path = raw_dir / f"{lbl}.log"
        csv_local = raw_dir / f"{lbl}-counters.csv"
        remote_ckpt = remote / f"{lbl}.npy"
        remote_csv = remote / f"{lbl}-counters.csv"
        env_vars = ["MALI_ALLOCATOR_STATS=1", "MALI_IREE_TUNING_SPEC="]
        prefix = []
        if platform == "cpu":
            env_vars.extend(cpu_env)
            prefix.extend(cpu_prefix)
        cmd = [
            *prefix, "env", *env_vars, "sh", phone_dir / "pjrt/run_on_phone.sh",
            "--python" if platform == "mali" else "--script",
            remote / "campaign_vision_trial.py",
            "--model", model, "--platform", platform, "--precision", precision,
            "--data", phone_dir / "cifar10", "--checkpoint", remote_ckpt,
            "--batch", str(batch), "--steps", str(steps),
            "--split-standard", split_standard,
            "--bg-monitor", "--bg-interval-s", "1.0",
        ]
        if resnet_im2col:
            cmd.append("--resnet-im2col")
        if resnet_pad_stem:
            cmd.append("--resnet-pad-stem")
        if with_sampler:
            cmd.extend(["--sampler", phone_dir / "vit-frequency/gpu_freq_sampler",
                        "--counters-out", remote_csv, "--interval-ms", "100"])

        before = before_bundle["thermal_before"]
        print(
            f"RUN {lbl} at CPU={before['celsius']['CPU']:.2f} GPU={before['celsius']['GPU']:.2f} "
            f"pre_bg={before_bundle['bg_before']['proc_stat_cpu_pct']:.1f}%",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))],
                                  stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if proc.returncode == 255:
            raise subprocess.CalledProcessError(255, cmd, output=text[-500:])
        if proc.returncode != 0:
            raise RuntimeError(f"{lbl} failed (rc={proc.returncode}), see {log_path}\n{text[-1500:]}")
        row = json.loads(next(l for l in text.splitlines() if l.startswith("VISION_RESULT ")).removeprefix("VISION_RESULT "))
        assert row["train_s"] >= MIN_SECONDS, f"{lbl} window too short: {row['train_s']:.3f}s"
        row["label"] = lbl
        if with_sampler:
            adb("pull", remote_csv, csv_local)
            counters = slice_window(parse_csv_rows(csv_local), "train_start", "train_end")
            row["counters"] = counters
            row["effective_gpu_mhz_over_train_s"] = counters["gpu_active_cycles"] / row["train_s"] / 1e6
        return row

    row = run_controlled_safe(raw_dir, label, execute_fn, resume=resume)
    freq_s = f", active_Mcycles/s={row['effective_gpu_mhz_over_train_s']:.1f}" if with_sampler else ""
    bg_s = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%"
    print(f"  {label}: {row['train_s']:.3f}s, {row['examples_per_s']:.2f} img/s{freq_s}{bg_s}, GPU->{row['thermal_after']['celsius']['GPU']:.2f}C", flush=True)
    return row


def run_mlp(phone_dir, remote, raw_dir, label, *, platform, case_arg, spec="", cpu_env=(), cpu_prefix=(), use_sampler=False, resume=False):
    with_sampler = use_sampler and platform == "mali"

    def execute_fn(lbl, before_bundle):
        log_path = raw_dir / f"{lbl}.log"
        csv_local = raw_dir / f"{lbl}-counters.csv"
        remote_csv = remote / f"{lbl}-counters.csv"
        env_vars = ["MALI_ALLOCATOR_STATS=1", f"MALI_IREE_TUNING_SPEC={spec}"]
        prefix = []
        if platform == "cpu":
            env_vars.extend(cpu_env)
            prefix.extend(cpu_prefix)
        cmd = [
            *prefix, "env", *env_vars, "sh", phone_dir / "pjrt/run_on_phone.sh",
            "--python" if platform == "mali" else "--script",
            remote / "campaign_mlp_trial.py",
            "--platform", platform, "--case", case_arg, "--blocks", "12",
            "--bg-monitor", "--bg-interval-s", "1.0",
        ]
        if with_sampler:
            cmd.extend(["--sampler", phone_dir / "vit-frequency/gpu_freq_sampler",
                        "--counters-out", remote_csv, "--interval-ms", "100"])

        before = before_bundle["thermal_before"]
        print(
            f"RUN {lbl} at CPU={before['celsius']['CPU']:.2f} GPU={before['celsius']['GPU']:.2f} "
            f"pre_bg={before_bundle['bg_before']['proc_stat_cpu_pct']:.1f}%",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))],
                                  stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if proc.returncode == 255:
            raise subprocess.CalledProcessError(255, cmd, output=text[-500:])
        if proc.returncode != 0:
            raise RuntimeError(f"{lbl} failed (rc={proc.returncode}), see {log_path}\n{text[-1500:]}")
        row = json.loads(next(l for l in text.splitlines() if l.startswith("MLP_RESULT ")).removeprefix("MLP_RESULT "))
        assert abs(row["eval_loss_after"] - 0.3545) <= 0.001, row["eval_loss_after"]
        assert abs(row["ndcg_at_5"] - 0.9831) <= 0.001, row["ndcg_at_5"]
        assert row["total_train_s"] >= MIN_SECONDS
        row["label"] = lbl
        if with_sampler:
            adb("pull", remote_csv, csv_local)
            counters = slice_window(parse_csv_rows(csv_local), "train_start", "train_end")
            row["counters"] = counters
            row["effective_gpu_mhz_over_train_s"] = counters["gpu_active_cycles"] / row["total_train_s"] / 1e6
        return row

    row = run_controlled_safe(raw_dir, label, execute_fn, resume=resume)
    freq_s = f", active_Mcycles/s={row['effective_gpu_mhz_over_train_s']:.1f}" if with_sampler else ""
    bg_s = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%"
    print(f"  {label}: {row['total_train_s']:.3f}s, {row['pairs_per_s']:.0f} pairs/s{freq_s}{bg_s}, GPU->{row['thermal_after']['celsius']['GPU']:.2f}C", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Reuse completed raw/<label>.json files if present.")
    args = parser.parse_args()

    init_campaign_device_state()
    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote = args.phone_dir / "campaign-c"
    shell("mkdir", "-p", remote)
    for name in ("campaign_vision_trial.py", "campaign_mlp_trial.py"):
        adb("push", CAMPAIGN / name, remote / name)
    adb("push", BENCH / "data/valhall-y36m/reuse-gradients.mlir", remote / "reuse-gradients.mlir")

    # Build list of all Issue 1 tasks per round (rotating order per round across models/configs!)
    # 6 MLP CPU configs + 3 ResNet CPU configs + 12 ViT CPU configs + 3 Mali drift references = 24 tasks/round
    mlp_cpu_tasks = [("mlp", prec, cpu_name, env, pfx) for prec in ("fp32", "mixed") for cpu_name, env, pfx in CPU_MODES]
    resnet_cpu_tasks = [("resnet", "fp32", cpu_name, env, pfx) for cpu_name, env, pfx in CPU_MODES]
    vit_cpu_tasks = [("vit", batch, prec, cpu_name, env, pfx) for batch in (64, 128) for prec in ("fp32", "mixed") for cpu_name, env, pfx in CPU_MODES]
    mali_ref_tasks = [("ref-mlp-packed",), ("ref-resnet-pad4",), ("ref-vit-b64-mixed",)]

    records = []
    for r in range(1, args.repeats + 1):
        # Rotate order cleanly inside each group and alternate Mali refs
        mo = (r - 1) % len(mlp_cpu_tasks)
        ro = (r - 1) % len(resnet_cpu_tasks)
        vo = (r - 1) % len(vit_cpu_tasks)
        rf_o = (r - 1) % len(mali_ref_tasks)

        for item in mali_ref_tasks[rf_o:] + mali_ref_tasks[:rf_o]:
            tag = item[0]
            if tag == "ref-mlp-packed":
                row = run_mlp(args.phone_dir, remote, raw_dir, f"issue1-{tag}-r{r}",
                              platform="mali", case_arg="mixed-packed", spec=str(remote / "reuse-gradients.mlir"),
                              use_sampler=True, resume=args.resume)
            elif tag == "ref-resnet-pad4":
                row = run_vision(args.phone_dir, remote, raw_dir, f"issue1-{tag}-r{r}",
                                 model="resnet-8", batch=16, steps=280, platform="mali", precision="fp32",
                                 resnet_im2col=True, resnet_pad_stem=True, use_sampler=True, resume=args.resume)
            else:
                row = run_vision(args.phone_dir, remote, raw_dir, f"issue1-{tag}-r{r}",
                                 model="tiny-vit", batch=64, steps=125, platform="mali", precision="mixed",
                                 use_sampler=True, resume=args.resume)
            row.update(group=tag, round=r)
            records.append(row)

        for _, prec, cpu_name, env, pfx in mlp_cpu_tasks[mo:] + mlp_cpu_tasks[:mo]:
            row = run_mlp(args.phone_dir, remote, raw_dir, f"issue1-mlp-cpu-{prec}-{cpu_name}-r{r}",
                          platform="cpu", case_arg=prec, cpu_env=env, cpu_prefix=pfx, use_sampler=False, resume=args.resume)
            row.update(group="mlp-cpu", cpu_mode=cpu_name, precision=prec, round=r)
            records.append(row)

        for _, prec, cpu_name, env, pfx in resnet_cpu_tasks[ro:] + resnet_cpu_tasks[:ro]:
            row = run_vision(args.phone_dir, remote, raw_dir, f"issue1-resnet-b16-cpu-fp32-{cpu_name}-r{r}",
                             model="resnet-8", batch=16, steps=280, platform="cpu", precision="fp32",
                             cpu_env=env, cpu_prefix=pfx, split_standard="false", use_sampler=False, resume=args.resume)
            row.update(group="resnet-cpu", cpu_mode=cpu_name, precision="fp32", round=r)
            records.append(row)

        for _, batch, prec, cpu_name, env, pfx in vit_cpu_tasks[vo:] + vit_cpu_tasks[:vo]:
            steps = 125 if batch == 64 else 55
            row = run_vision(args.phone_dir, remote, raw_dir, f"issue1-vit-b{batch}-cpu-{prec}-{cpu_name}-r{r}",
                             model="tiny-vit", batch=batch, steps=steps, platform="cpu", precision=prec,
                             cpu_env=env, cpu_prefix=pfx, use_sampler=False, resume=args.resume)
            row.update(group=f"vit-b{batch}-cpu", cpu_mode=cpu_name, precision=prec, round=r)
            records.append(row)

    # Summarize fastest CPU per model/batch and check Mali drift vs main_sweep_results.json
    main_ms = json.loads((CAMPAIGN / "main_sweep_results.json").read_text(encoding="utf-8"))

    mlp_summary = {}
    for prec in ("fp32", "mixed"):
        for cpu_name, _, _ in CPU_MODES:
            sub = [x for x in records if x.get("group") == "mlp-cpu" and x["precision"] == prec and x["cpu_mode"] == cpu_name]
            ts = [x["total_train_s"] for x in sub]
            mlp_summary[f"{prec}-{cpu_name}"] = {"train_s": ts, "median_s": median(ts), "pairs_per_s_median": median(x["pairs_per_s"] for x in sub)}
    best_mlp_cpu = min(mlp_summary, key=lambda k: mlp_summary[k]["median_s"])
    mlp_mali_ref_s = [x["total_train_s"] for x in records if x["group"] == "ref-mlp-packed"]

    rn_summary = {}
    for cpu_name, _, _ in CPU_MODES:
        sub = [x for x in records if x.get("group") == "resnet-cpu" and x["cpu_mode"] == cpu_name]
        vals = [x["examples_per_s"] for x in sub]
        rn_summary[f"fp32-{cpu_name}"] = {"img_per_s": vals, "median_img_per_s": median(vals)}
    best_rn_cpu = max(rn_summary, key=lambda k: rn_summary[k]["median_img_per_s"])
    rn_mali_ref = [x["examples_per_s"] for x in records if x["group"] == "ref-resnet-pad4"]

    vit_summary = {}
    for batch in (64, 128):
        vit_summary[str(batch)] = {}
        for prec in ("fp32", "mixed"):
            for cpu_name, _, _ in CPU_MODES:
                sub = [x for x in records if x.get("group") == f"vit-b{batch}-cpu" and x["precision"] == prec and x["cpu_mode"] == cpu_name]
                vals = [x["examples_per_s"] for x in sub]
                vit_summary[str(batch)][f"{prec}-{cpu_name}"] = {"img_per_s": vals, "median_img_per_s": median(vals)}
    best_vit_cpu = {str(b): max(vit_summary[str(b)], key=lambda k: vit_summary[str(b)][k]["median_img_per_s"]) for b in (64, 128)}
    vit_b64_mali_ref = [x["examples_per_s"] for x in records if x["group"] == "ref-vit-b64-mixed"]

    summary = {
        "mlp_cpu": mlp_summary,
        "best_mlp_cpu": best_mlp_cpu,
        "mlp_mali_packed_ref_s": mlp_mali_ref_s,
        "mlp_mali_packed_ref_median_s": median(mlp_mali_ref_s),
        "mlp_mali_packed_main_median_s": main_ms["mlp_summary"]["medians_train_s"]["mali-mixed-packed"],
        "resnet_cpu": rn_summary,
        "best_resnet_cpu": best_rn_cpu,
        "resnet_mali_pad4_ref_img_s": rn_mali_ref,
        "resnet_mali_pad4_ref_median": median(rn_mali_ref),
        "resnet_mali_pad4_main_median": main_ms["resnet_summary"]["medians_img_per_s"]["mali-im2col-pad4"],
        "vit_cpu": vit_summary,
        "best_vit_cpu": best_vit_cpu,
        "vit_b64_mali_mixed_ref_img_s": vit_b64_mali_ref,
        "vit_b64_mali_mixed_ref_median": median(vit_b64_mali_ref),
        "vit_b64_mali_mixed_main_median": next(r["medians_img_per_s"]["mali-mixed"] for r in main_ms["vit_summary"] if r["batch"] == 64),
    }

    out = {"issue": 1, "repeats": args.repeats, "cpu_modes": [m[0] for m in CPU_MODES], "summary": summary, "trials": records}
    write_json(HERE / "issue1_cpu_results.json", out)
    print("ISSUE 1 SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
