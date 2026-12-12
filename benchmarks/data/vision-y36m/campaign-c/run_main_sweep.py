"""Unified Campaign C main sweep across Tiny ViT (b2-b128), MLP (b4096), and ResNet-8 (b16)."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
from statistics import median
import subprocess
import sys

import numpy as np

BENCH = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(BENCH))
from run_vision_y36m import LOSS_ATOL, LOSS_RTOL, WEIGHT_RELATIVE_L2, adb, shell, write_json

sys.path.insert(0, str(HERE))
from campaign_control import init_campaign_device_state, run_controlled_attempt

COOLDOWN = 20
MAX_START_C = 38
MIN_SECONDS = 10.0

VIT_BATCHES = (2, 4, 8, 16, 32, 64, 128)
VIT_INITIAL_STEPS = {2: 700, 4: 450, 8: 315, 16: 225, 32: 180, 64: 125, 128: 55}
VIT_CASES = ("cpu-fp32", "cpu-mixed", "mali-fp32", "mali-mixed")

MLP_CASES = ("cpu-fp32", "cpu-mixed", "mali-mixed-default", "mali-mixed-packed")
RESNET_CASES = ("cpu-native", "mali-im2col-pad4")
RESNET_INITIAL_STEPS = 280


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
        "active_bin_mhz_median": median(active_mhz) if active_mhz else None,
        "active_bin_mhz_max": max(active_mhz) if active_mhz else None,
        "core_over_gpu_ratio": core_cycles / gpu_cycles if gpu_cycles else None,
        "fma_util_pct_core_weighted": (
            sum(r["fma_util_pct"] * r["core_active_cycles"] for r in segment) / core_cycles if core_cycles else None
        ),
    }


def resolve_cpu_prefix(setting_name):
    if setting_name == "default":
        return [], []
    if setting_name == "nproc2":
        return ["NPROC=2"], []
    if setting_name == "pin-2big":
        return [], ["taskset", "c0"]
    if setting_name == "pin-all8":
        return [], ["taskset", "ff"]
    raise ValueError(f"Unknown CPU setting: {setting_name}")


def stage(phone_dir):
    remote = phone_dir / "campaign-c"
    shell("mkdir", "-p", remote)
    for name in ("campaign_vision_trial.py", "campaign_mlp_trial.py"):
        adb("push", HERE / name, remote / name)
    adb("push", BENCH / "data/valhall-y36m/reuse-gradients.mlir", remote / "reuse-gradients.mlir")
    return remote


def run_vision_trial(phone_dir, remote, raw_dir, label, *, model, batch, steps, platform, precision,
                     cpu_env=(), cpu_prefix=(), resnet_im2col=False, resnet_pad_stem=False,
                     split_standard="auto", save_ckpt=True, use_sampler=True, allow_anomaly_retry=True):
    with_sampler = use_sampler and platform == "mali"

    def execute_fn(lbl, before_bundle):
        ckpt_local = raw_dir / f"{lbl}.npy"
        log_path = raw_dir / f"{lbl}.log"
        csv_local = raw_dir / f"{lbl}-counters.csv"
        remote_ckpt = remote / f"{lbl}.npy"
        remote_csv = remote / f"{lbl}-counters.csv"
        env_vars = ["MALI_ALLOCATOR_STATS=1", "MALI_IREE_TUNING_SPEC="]
        prefix = []
        if platform == "cpu":
            env_vars.extend(cpu_env)
            prefix.extend(cpu_prefix)
        cmd = [*prefix, "env", *env_vars, "sh", phone_dir / "pjrt/run_on_phone.sh",
               "--python" if platform == "mali" else "--script",
               remote / "campaign_vision_trial.py",
               "--model", model, "--platform", platform, "--precision", precision,
               "--data", phone_dir / "cifar10", "--checkpoint", remote_ckpt,
               "--batch", str(batch), "--steps", str(steps),
               "--split-standard", split_standard,
               "--bg-monitor", "--bg-interval-s", "1.0"]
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
        if proc.returncode != 0:
            raise RuntimeError(f"{lbl} failed (rc={proc.returncode}), see {log_path}\n{text[-1500:]}")
        row = json.loads(next(l for l in text.splitlines() if l.startswith("VISION_RESULT ")).removeprefix("VISION_RESULT "))
        alloc = [json.loads(l.removeprefix("MALI_ALLOCATOR_STATS ")) for l in text.splitlines() if l.startswith("MALI_ALLOCATOR_STATS ")]
        row.update(label=lbl, iree_allocator=next((a for a in alloc if a), None))
        if save_ckpt:
            adb("pull", remote_ckpt, ckpt_local)
        if with_sampler:
            adb("pull", remote_csv, csv_local)
            counters = slice_window(parse_csv_rows(csv_local), "train_start", "train_end")
            row["counters"] = counters
            row["effective_gpu_mhz_over_train_s"] = counters["gpu_active_cycles"] / row["train_s"] / 1e6
        return row

    row = run_controlled_attempt(
        raw_dir, label, execute_fn, cooldown=COOLDOWN, max_start_c=MAX_START_C, allow_anomaly_retry=allow_anomaly_retry
    )
    freq_s = f", active_Mcycles/s={row['effective_gpu_mhz_over_train_s']:.1f}" if with_sampler else ""
    bg_s = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%" if row.get("bg_during") else ""
    print(f"  {label}: {row['train_s']:.3f}s, {row['examples_per_s']:.2f} img/s{freq_s}{bg_s}, GPU->{row['thermal_after']['celsius']['GPU']:.2f}C", flush=True)
    return row


def run_mlp_trial(phone_dir, remote, raw_dir, label, case_name, *, blocks=12, cpu_env=(), cpu_prefix=(), save_ckpt=False, use_sampler=True, allow_anomaly_retry=True):
    if case_name == "cpu-fp32":
        platform, case_arg, spec = "cpu", "fp32", ""
    elif case_name == "cpu-mixed":
        platform, case_arg, spec = "cpu", "mixed", ""
    elif case_name == "mali-mixed-default":
        platform, case_arg, spec = "mali", "mixed", ""
    elif case_name == "mali-mixed-packed":
        platform, case_arg, spec = "mali", "mixed-packed", str(remote / "reuse-gradients.mlir")
    else:
        raise ValueError(case_name)
    with_sampler = use_sampler and platform == "mali"

    def execute_fn(lbl, before_bundle):
        ckpt_local = raw_dir / f"{lbl}.npy"
        log_path = raw_dir / f"{lbl}.log"
        csv_local = raw_dir / f"{lbl}-counters.csv"
        remote_ckpt = remote / f"{lbl}.npy"
        remote_csv = remote / f"{lbl}-counters.csv"
        env_vars = ["MALI_ALLOCATOR_STATS=1", f"MALI_IREE_TUNING_SPEC={spec}"]
        prefix = []
        if platform == "cpu":
            env_vars.extend(cpu_env)
            prefix.extend(cpu_prefix)
        cmd = [*prefix, "env", *env_vars, "sh", phone_dir / "pjrt/run_on_phone.sh",
               "--python" if platform == "mali" else "--script",
               remote / "campaign_mlp_trial.py",
               "--platform", platform, "--case", case_arg, "--blocks", str(blocks),
               "--bg-monitor", "--bg-interval-s", "1.0"]
        if save_ckpt:
            cmd.extend(["--checkpoint", remote_ckpt])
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
        if proc.returncode != 0:
            raise RuntimeError(f"{lbl} failed (rc={proc.returncode}), see {log_path}\n{text[-1500:]}")
        row = json.loads(next(l for l in text.splitlines() if l.startswith("MLP_RESULT ")).removeprefix("MLP_RESULT "))
        if blocks == 12:
            assert abs(row["eval_loss_after"] - 0.3545) <= 0.001, row["eval_loss_after"]
            assert abs(row["ndcg_at_5"] - 0.9831) <= 0.001, row["ndcg_at_5"]
            assert row["total_train_s"] >= MIN_SECONDS
        alloc = [json.loads(l.removeprefix("MALI_ALLOCATOR_STATS ")) for l in text.splitlines() if l.startswith("MALI_ALLOCATOR_STATS ")]
        row.update(label=lbl, case_name=case_name, iree_allocator=next((a for a in alloc if a), None))
        if save_ckpt:
            adb("pull", remote_ckpt, ckpt_local)
        if with_sampler:
            adb("pull", remote_csv, csv_local)
            counters = slice_window(parse_csv_rows(csv_local), "train_start", "train_end")
            row["counters"] = counters
            row["effective_gpu_mhz_over_train_s"] = counters["gpu_active_cycles"] / row["total_train_s"] / 1e6
        return row

    row = run_controlled_attempt(
        raw_dir, label, execute_fn, cooldown=COOLDOWN, max_start_c=MAX_START_C, allow_anomaly_retry=allow_anomaly_retry
    )
    freq_s = f", active_Mcycles/s={row['effective_gpu_mhz_over_train_s']:.1f}" if with_sampler else ""
    bg_s = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%" if row.get("bg_during") else ""
    print(f"  {label}: {row['total_train_s']:.3f}s, {row['pairs_per_s']:.0f} pairs/s{freq_s}{bg_s}, GPU->{row['thermal_after']['celsius']['GPU']:.2f}C", flush=True)
    return row


def run_resnet_oob_failure(phone_dir, remote, raw_dir):
    out_json = HERE / "resnet_oob_native_compile_error.json"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    from campaign_control import finish_run_snapshot, prepare_for_run
    before_bundle = prepare_for_run(cooldown=COOLDOWN, max_start_c=MAX_START_C)
    log_path = raw_dir / "resnet-b16-mali-fp32-oob-native.log"
    cmd = ["env", "MALI_IREE_TUNING_SPEC=", "sh", phone_dir / "pjrt/run_on_phone.sh",
           "--python", remote / "campaign_vision_trial.py",
           "--model", "resnet-8", "--platform", "mali", "--precision", "fp32",
           "--data", phone_dir / "cifar10", "--checkpoint", remote / "oob-fail.npy",
           "--batch", "16", "--steps", "24", "--split-standard", "false"]
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))],
                              stdout=log, stderr=subprocess.STDOUT, timeout=600)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    assert proc.returncode != 0, "Expected out-of-the-box unsplit ResNet-8 native conv to fail compilation"
    payload = {
        "returncode": proc.returncode,
        **before_bundle,
        **finish_run_snapshot(),
        "log_file": str(log_path.relative_to(HERE)),
        "error_tail": text.splitlines()[-40:],
    }
    write_json(out_json, payload)
    print("Captured ResNet-8 OOB native conv compile failure:", payload["error_tail"][-5:], flush=True)
    return payload


def check_vision_numeric(raw_dir, cand, ref, *, strip_pad4=False):
    for key in ("model", "batch", "steps", "seed", "training_indices_sha256", "validation_indices_sha256"):
        assert cand[key] == ref[key], key
    x = np.load(raw_dir / f"{cand['label']}.npy", allow_pickle=False).astype(np.float64)
    padded_max = None
    if strip_pad4 and cand.get("standard_conv") == "im2col-pad4":
        stem = x[:576].reshape(3, 3, 4, 16)
        padded_max = float(np.max(np.abs(stem[:, :, 3, :])))
        x = np.concatenate((stem[:, :, :3, :].ravel(), x[576:]))
    y = np.load(raw_dir / f"{ref['label']}.npy", allow_pickle=False).astype(np.float64)
    diff = x - y
    l2 = float((diff @ diff) ** 0.5 / (y @ y) ** 0.5)
    loss, exp = np.asarray(cand["training_loss"]), np.asarray(ref["training_loss"])
    return {
        "reference": ref["label"],
        "max_abs_loss_error": float(np.max(np.abs(loss - exp))),
        "relative_l2_checkpoint_error": l2,
        "max_abs_added_channel_weight": padded_max,
        "pass": bool(np.allclose(loss, exp, atol=LOSS_ATOL, rtol=LOSS_RTOL) and l2 <= WEIGHT_RELATIVE_L2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--cpu-setting", help="Override Step 0 selected_cpu_setting (default: read step0_cpu_affinity.json)")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    init_campaign_device_state()
    if args.cpu_setting:
        cpu_setting = args.cpu_setting
    else:
        step0 = json.loads((HERE / "step0_cpu_affinity.json").read_text(encoding="utf-8"))
        cpu_setting = step0["selected_cpu_setting"]
    cpu_env, cpu_prefix = resolve_cpu_prefix(cpu_setting)
    print(f"Campaign C locked CPU setting: {cpu_setting} (env={cpu_env}, prefix={cpu_prefix})", flush=True)

    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote = stage(args.phone_dir)

    oob_error = run_resnet_oob_failure(args.phone_dir, remote, raw_dir)

    vit_steps = dict(VIT_INITIAL_STEPS)
    resnet_steps = RESNET_INITIAL_STEPS

    controls = []
    vit_trials = {b: [] for b in VIT_BATCHES}
    mlp_trials = []
    resnet_trials = []

    for r in range(1, args.repeats + 1):
        # 1. Fixed round control (Tiny ViT b8 CPU FP32)
        ctrl = run_vision_trial(
            args.phone_dir, remote, raw_dir, f"main-control-vit-b8-cpu-fp32-r{r}",
            model="tiny-vit", batch=8, steps=315, platform="cpu", precision="fp32",
            cpu_env=cpu_env, cpu_prefix=cpu_prefix, save_ckpt=False,
        )
        ctrl["round"] = r
        controls.append(ctrl)

        # 2. Tiny ViT b2..b128 (rotating batch order and rotating case order)
        b_off = (r - 1) % len(VIT_BATCHES)
        for batch in VIT_BATCHES[b_off:] + VIT_BATCHES[:b_off]:
            c_off = (r - 1 + VIT_BATCHES.index(batch)) % len(VIT_CASES)
            steps = vit_steps[batch]
            for case in VIT_CASES[c_off:] + VIT_CASES[:c_off]:
                platform, prec = case.split("-")
                row = run_vision_trial(
                    args.phone_dir, remote, raw_dir, f"main-vit-b{batch}-s{steps}-{case}-r{r}",
                    model="tiny-vit", batch=batch, steps=steps, platform=platform, precision=prec,
                    cpu_env=cpu_env, cpu_prefix=cpu_prefix, save_ckpt=False,
                )
                assert row["train_s"] >= MIN_SECONDS, f"{row['label']} < {MIN_SECONDS}s: {row['train_s']}"
                row.update(batch=batch, case=case, round=r)
                vit_trials[batch].append(row)

        # 3. MLP b4096 96-step (rotating case order)
        m_off = (r - 1) % len(MLP_CASES)
        for mcase in MLP_CASES[m_off:] + MLP_CASES[:m_off]:
            row = run_mlp_trial(
                args.phone_dir, remote, raw_dir, f"main-mlp-{mcase}-r{r}",
                mcase, cpu_env=cpu_env, cpu_prefix=cpu_prefix, save_ckpt=False,
            )
            row["round"] = r
            mlp_trials.append(row)

        # 4. ResNet-8 b16 FP32 (rotating case order)
        rn_off = (r - 1) % len(RESNET_CASES)
        for rcase in RESNET_CASES[rn_off:] + RESNET_CASES[:rn_off]:
            platform = "cpu" if rcase == "cpu-native" else "mali"
            row = run_vision_trial(
                args.phone_dir, remote, raw_dir, f"main-resnet-b16-s{resnet_steps}-{rcase}-r{r}",
                model="resnet-8", batch=16, steps=resnet_steps, platform=platform, precision="fp32",
                cpu_env=cpu_env, cpu_prefix=cpu_prefix,
                resnet_im2col=(rcase == "mali-im2col-pad4"),
                resnet_pad_stem=(rcase == "mali-im2col-pad4"),
                split_standard="false", save_ckpt=False,
            )
            assert row["train_s"] >= MIN_SECONDS, f"{row['label']} < {MIN_SECONDS}s: {row['train_s']}"
            row.update(case=rcase, round=r)
            resnet_trials.append(row)

    # 24-step numerical checks (Tiny ViT, MLP, ResNet-8)
    mlp_checks = {}
    for mcase in MLP_CASES:
        mlp_checks[mcase] = run_mlp_trial(
            args.phone_dir, remote, raw_dir, f"check24-mlp-{mcase}",
            mcase, blocks=3, cpu_env=cpu_env, cpu_prefix=cpu_prefix, save_ckpt=True, use_sampler=False,
            allow_anomaly_retry=False,
        )
    for mcase, cand in mlp_checks.items():
        x = np.load(raw_dir / f"{cand['label']}.npy", allow_pickle=False).astype(np.float64)
        cand["checks"] = {}
        for ref_case in ("cpu-fp32", "cpu-mixed"):
            ref = mlp_checks[ref_case]
            y = np.load(raw_dir / f"{ref['label']}.npy", allow_pickle=False).astype(np.float64)
            diff = x - y
            l2 = float((diff @ diff) ** 0.5 / (y @ y) ** 0.5)
            cand["checks"][ref_case] = {
                "relative_l2_checkpoint_error": l2,
                "eval_loss_abs_diff": abs(cand["eval_loss_after"] - ref["eval_loss_after"]),
                "pass": bool(l2 <= WEIGHT_RELATIVE_L2),
            }
    vit_numeric = {}
    for batch in VIT_BATCHES:
        checks = {}
        for case in VIT_CASES:
            platform, prec = case.split("-")
            checks[case] = run_vision_trial(
                args.phone_dir, remote, raw_dir, f"check24-vit-b{batch}-{case}",
                model="tiny-vit", batch=batch, steps=24, platform=platform, precision=prec,
                cpu_env=cpu_env, cpu_prefix=cpu_prefix, save_ckpt=True, use_sampler=False,
                allow_anomaly_retry=False,
            )
        for case, cand in checks.items():
            cand["checks"] = {
                "cpu_fp32": check_vision_numeric(raw_dir, cand, checks["cpu-fp32"]),
                "cpu_same_precision": check_vision_numeric(raw_dir, cand, checks[f"cpu-{cand['precision']}"]),
            }
        vit_numeric[str(batch)] = checks

    resnet_checks = {}
    for rcase in RESNET_CASES:
        platform = "cpu" if rcase == "cpu-native" else "mali"
        resnet_checks[rcase] = run_vision_trial(
            args.phone_dir, remote, raw_dir, f"check24-resnet-b16-{rcase}",
            model="resnet-8", batch=16, steps=24, platform=platform, precision="fp32",
            cpu_env=cpu_env, cpu_prefix=cpu_prefix,
            resnet_im2col=(rcase == "mali-im2col-pad4"),
            resnet_pad_stem=(rcase == "mali-im2col-pad4"),
            split_standard="false", save_ckpt=True, use_sampler=False,
            allow_anomaly_retry=False,
        )
    resnet_checks["mali-im2col-pad4"]["check_vs_cpu_native"] = check_vision_numeric(
        raw_dir, resnet_checks["mali-im2col-pad4"], resnet_checks["cpu-native"], strip_pad4=True
    )

    # Summarize
    vit_summary = []
    for batch in VIT_BATCHES:
        runs = vit_trials[batch]
        meds = {c: median(x["examples_per_s"] for x in runs if x["case"] == c) for c in VIT_CASES}
        freqs = {
            c: median(x["effective_gpu_mhz_over_train_s"] for x in runs if x["case"] == c)
            for c in ("mali-fp32", "mali-mixed")
        }
        best_cpu = max(("cpu-fp32", "cpu-mixed"), key=meds.__getitem__)
        best_mali = max(("mali-fp32", "mali-mixed"), key=meds.__getitem__)
        vit_summary.append({
            "batch": batch,
            "steps": runs[0]["steps"],
            "medians_img_per_s": meds,
            "mali_eff_mhz_median": freqs,
            "best_cpu": best_cpu,
            "best_mali": best_mali,
            "best_over_best": meds[best_mali] / meds[best_cpu],
            "same_prec_fp32": meds["mali-fp32"] / meds["cpu-fp32"],
            "same_prec_mixed": meds["mali-mixed"] / meds["cpu-mixed"],
        })

    mlp_med_s = {c: median(x["total_train_s"] for x in mlp_trials if x["case_name"] == c) for c in MLP_CASES}
    mlp_med_pairs = {c: median(x["pairs_per_s"] for x in mlp_trials if x["case_name"] == c) for c in MLP_CASES}
    mlp_best_cpu = min(("cpu-fp32", "cpu-mixed"), key=mlp_med_s.__getitem__)
    mlp_summary = {
        "medians_train_s": mlp_med_s,
        "medians_pairs_per_s": mlp_med_pairs,
        "mali_eff_mhz_median": {
            c: median(x["effective_gpu_mhz_over_train_s"] for x in mlp_trials if x["case_name"] == c)
            for c in ("mali-mixed-default", "mali-mixed-packed")
        },
        "best_cpu": mlp_best_cpu,
        "mali_default_over_best_cpu": mlp_med_s[mlp_best_cpu] / mlp_med_s["mali-mixed-default"],
        "mali_packed_over_best_cpu": mlp_med_s[mlp_best_cpu] / mlp_med_s["mali-mixed-packed"],
        "mali_packed_over_cpu_mixed": mlp_med_s["cpu-mixed"] / mlp_med_s["mali-mixed-packed"],
    }

    rn_meds = {c: median(x["examples_per_s"] for x in resnet_trials if x["case"] == c) for c in RESNET_CASES}
    resnet_summary = {
        "medians_img_per_s": rn_meds,
        "mali_im2col_pad4_eff_mhz_median": median(
            x["effective_gpu_mhz_over_train_s"] for x in resnet_trials if x["case"] == "mali-im2col-pad4"
        ),
        "mali_pad4_over_cpu_native": rn_meds["mali-im2col-pad4"] / rn_meds["cpu-native"],
        "oob_native_compile_error": oob_error,
    }

    ctrl_vals = [c["examples_per_s"] for c in controls]
    out = {
        "cpu_setting": cpu_setting,
        "cpu_env": cpu_env,
        "cpu_prefix": cpu_prefix,
        "repeats": args.repeats,
        "controls_cpu_fp32_b8": controls,
        "control_median_img_s": median(ctrl_vals),
        "control_range_pct": 100.0 * (max(ctrl_vals) - min(ctrl_vals)) / median(ctrl_vals),
        "vit_summary": vit_summary,
        "mlp_summary": mlp_summary,
        "resnet_summary": resnet_summary,
        "vit_trials": {str(k): v for k, v in vit_trials.items()},
        "mlp_trials": mlp_trials,
        "resnet_trials": resnet_trials,
        "vit_numerical_24": vit_numeric,
        "mlp_numerical_24": mlp_checks,
        "resnet_numerical_24": resnet_checks,
    }
    write_json(HERE / "main_sweep_results.json", out)
    print("UNIFIED MAIN SWEEP COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
