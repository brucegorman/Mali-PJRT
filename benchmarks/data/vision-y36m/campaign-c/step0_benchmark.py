"""Step 0 of Campaign C: XLA CPU thread/affinity baseline and HWCPipe sampler overhead check."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
from statistics import median
import subprocess
import sys

BENCH = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(BENCH))
from run_vision_y36m import adb, shell, write_json

sys.path.insert(0, str(HERE))
from campaign_control import init_campaign_device_state, run_controlled_attempt

COOLDOWN = 20
MAX_START_C = 38
MIN_SECONDS = 10.0

CPU_SETTINGS = (
    ("default", [], []),
    ("nproc2", ["NPROC=2"], []),
    ("pin-2big", [], ["taskset", "c0"]),
    ("pin-all8", [], ["taskset", "ff"]),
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


def stage(phone_dir):
    remote = phone_dir / "campaign-c"
    shell("mkdir", "-p", remote)
    for name in ("probe_cpu_threads.py", "campaign_vision_trial.py", "campaign_mlp_trial.py"):
        adb("push", HERE / name, remote / name)
    return remote


def run_thread_probes(phone_dir, remote, raw_dir):
    out_json = HERE / "step0_thread_probes.json"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    configs = [
        ("default", [], []),
        ("pin-2big", [], ["taskset", "c0"]),
        ("pin-all8", [], ["taskset", "ff"]),
        ("nproc2", ["NPROC=2"], []),
        ("xla-eigen-false", ["XLA_FLAGS=--xla_cpu_multi_thread_eigen=false"], []),
        ("tf-intra2", ["TF_NUM_INTRAOP_THREADS=2"], []),
    ]
    rows = []
    for label, env_vars, prefix in configs:
        cmd = [*prefix]
        if env_vars:
            cmd.extend(["env", *env_vars])
        cmd.extend(["sh", phone_dir / "pjrt/run_on_phone.sh", "--script", remote / "probe_cpu_threads.py"])
        text = shell(*cmd)
        probe_line = next(line for line in text.splitlines() if line.startswith("THREAD_PROBE "))
        payload = json.loads(probe_line.removeprefix("THREAD_PROBE "))
        payload["label"] = label
        payload["env_vars"] = env_vars
        payload["prefix"] = prefix
        rows.append(payload)
        active = [t for t in payload["threads"] if t["tick_delta"] > 0 and t["tid"] != payload["monitor_tid"] and t["tid"] != payload["main_tid"]]
        print(
            f"[probe] {label:16s}: aff={payload['sched_getaffinity']}, total_th={payload['total_threads']}, "
            f"active_workers={len(active)}, img/s={payload['img_per_s']:.2f}",
            flush=True,
        )
    write_json(out_json, {"probes": rows})
    return {"probes": rows}


def run_vision_one(phone_dir, remote, raw_dir, label, *, model, batch, steps, platform, precision,
                   env_vars=(), prefix=(), use_sampler=False, use_bg_monitor=True, allow_anomaly_retry=True):
    def execute_fn(lbl, before_bundle):
        log_path = raw_dir / f"{lbl}.log"
        csv_local = raw_dir / f"{lbl}-counters.csv"
        remote_ckpt = remote / f"{lbl}.npy"
        remote_csv = remote / f"{lbl}-counters.csv"
        cmd = ["env", "MALI_ALLOCATOR_STATS=1", "MALI_IREE_TUNING_SPEC=", *env_vars]
        if prefix:
            cmd = [*prefix, *cmd]
        cmd.extend([
            "sh", phone_dir / "pjrt/run_on_phone.sh",
            "--python" if platform == "mali" else "--script",
            remote / "campaign_vision_trial.py",
            "--model", model,
            "--platform", platform,
            "--precision", precision,
            "--data", phone_dir / "cifar10",
            "--checkpoint", remote_ckpt,
            "--batch", str(batch),
            "--steps", str(steps),
        ])
        if use_sampler:
            cmd.extend(["--sampler", phone_dir / "vit-frequency/gpu_freq_sampler", "--counters-out", remote_csv, "--interval-ms", "100"])
        if use_bg_monitor:
            cmd.extend(["--bg-monitor", "--bg-interval-s", "1.0"])
        before = before_bundle["thermal_before"]
        print(
            f"RUN {lbl} at CPU={before['celsius']['CPU']:.2f} GPU={before['celsius']['GPU']:.2f} "
            f"pre_bg={before_bundle['bg_before']['proc_stat_cpu_pct']:.1f}%",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"{lbl} failed (rc={proc.returncode}), see {log_path}\n{text[-1200:]}")
        row = json.loads(next(l for l in text.splitlines() if l.startswith("VISION_RESULT ")).removeprefix("VISION_RESULT "))
        assert row["train_s"] >= MIN_SECONDS, f"{lbl} window too short: {row['train_s']:.3f}s"
        row["label"] = lbl
        if use_sampler:
            adb("pull", remote_csv, csv_local)
            counters = slice_window(parse_csv_rows(csv_local), "train_start", "train_end")
            row["counters"] = counters
            row["effective_gpu_mhz_over_train_s"] = counters["gpu_active_cycles"] / row["train_s"] / 1e6
        return row

    row = run_controlled_attempt(
        raw_dir, label, execute_fn, cooldown=COOLDOWN, max_start_c=MAX_START_C, allow_anomaly_retry=allow_anomaly_retry
    )
    freq_str = f", active_Mcycles/s={row['effective_gpu_mhz_over_train_s']:.1f}" if use_sampler else ""
    bg_str = ""
    if row.get("bg_during"):
        bg_str = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%"
    print(f"  {label}: {row['train_s']:.3f} s, {row['examples_per_s']:.2f} img/s{freq_str}{bg_str}, GPU->{row['thermal_after']['celsius']['GPU']:.2f}C", flush=True)
    return row


def run_cpu_affinity_sweep(phone_dir, remote, raw_dir, steps=120, repeats=3):
    out_json = HERE / "step0_cpu_affinity.json"
    cases = [(prec, setting, env_vars, prefix) for prec in ("fp32", "mixed") for setting, env_vars, prefix in CPU_SETTINGS]
    trials = []
    for r in range(1, repeats + 1):
        offset = (r - 1) % len(cases)
        order = cases[offset:] + cases[:offset]
        for prec, setting, env_vars, prefix in order:
            label = f"step0-vit-b16-cpu-{prec}-{setting}-r{r}"
            row = run_vision_one(
                phone_dir, remote, raw_dir, label,
                model="tiny-vit", batch=16, steps=steps, platform="cpu", precision=prec,
                env_vars=env_vars, prefix=prefix, use_sampler=False,
            )
            row["setting"] = setting
            row["round"] = r
            trials.append(row)

    summary = {}
    for prec in ("fp32", "mixed"):
        summary[prec] = {}
        for setting, _, _ in CPU_SETTINGS:
            vals = [t["examples_per_s"] for t in trials if t["precision"] == prec and t["setting"] == setting]
            ts = [t["train_s"] for t in trials if t["precision"] == prec and t["setting"] == setting]
            summary[prec][setting] = {
                "img_per_s": vals,
                "median_img_per_s": median(vals),
                "train_s": ts,
                "median_train_s": median(ts),
            }
    best_by_prec = {prec: max(summary[prec], key=lambda k: summary[prec][k]["median_img_per_s"]) for prec in ("fp32", "mixed")}
    overall_best = max(
        (s for s, _, _ in CPU_SETTINGS),
        key=lambda s: min(summary["fp32"][s]["median_img_per_s"], summary["mixed"][s]["median_img_per_s"]),
    )
    payload = {"batch": 16, "steps": steps, "repeats": repeats, "summary": summary, "best_by_precision": best_by_prec, "selected_cpu_setting": overall_best, "trials": trials}
    write_json(out_json, payload)
    print("STEP 0 CPU AFFINITY SUMMARY:", json.dumps({"summary": summary, "selected": overall_best}, indent=2), flush=True)
    return payload


def run_sampler_overhead(phone_dir, remote, raw_dir, repeats=3):
    """Verify overhead of HWCPipe + /proc 1s monitor on Mali (b64/b16) and /proc 1s monitor on CPU (b16 pin-2big)."""
    out_json = HERE / "step0_sampler_overhead.json"
    trials = []
    specs = [
        ("mali_b64_mixed", "mali", "mixed", 64, 125, ()),
        ("mali_b16_mixed", "mali", "mixed", 16, 225, ()),
        ("cpu_b16_fp32_pin2big", "cpu", "fp32", 16, 120, ("taskset", "c0")),
    ]
    for name, platform, precision, batch, steps, prefix in specs:
        seq = [False, True, True, False, False, True][: 2 * repeats]
        off_i = on_i = 0
        for use_mon in seq:
            if use_mon:
                on_i += 1
                idx = on_i
            else:
                off_i += 1
                idx = off_i
            tag = "on" if use_mon else "off"
            label = f"step0-mon-{name}-{tag}-r{idx}"
            row = run_vision_one(
                phone_dir, remote, raw_dir, label,
                model="tiny-vit", batch=batch, steps=steps, platform=platform, precision=precision,
                prefix=prefix,
                use_sampler=(use_mon and platform == "mali"),
                use_bg_monitor=use_mon,
                allow_anomaly_retry=use_mon,
            )
            row["overhead_case"] = name
            row["monitor_mode"] = tag
            row["pair_repeat"] = idx
            trials.append(row)

    summary = {}
    for name, *_ in specs:
        off_vals = [t["examples_per_s"] for t in trials if t["overhead_case"] == name and t["monitor_mode"] == "off"]
        on_vals = [t["examples_per_s"] for t in trials if t["overhead_case"] == name and t["monitor_mode"] == "on"]
        off_med = median(off_vals)
        on_med = median(on_vals)
        summary[name] = {
            "off_img_per_s": off_vals,
            "on_img_per_s": on_vals,
            "off_median_img_per_s": off_med,
            "on_median_img_per_s": on_med,
            "on_vs_off_pct": 100.0 * (on_med / off_med - 1.0),
        }
    write_json(out_json, {"summary": summary, "trials": trials})
    print("STEP 0 MONITOR OVERHEAD:", json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--only", choices=("all", "probes", "affinity", "overhead"), default="all")
    args = parser.parse_args()

    init_campaign_device_state()
    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote = stage(args.phone_dir)

    if args.only in ("all", "probes"):
        run_thread_probes(args.phone_dir, remote, raw_dir)
    if args.only in ("all", "affinity"):
        run_cpu_affinity_sweep(args.phone_dir, remote, raw_dir)
    if args.only in ("all", "overhead"):
        run_sampler_overhead(args.phone_dir, remote, raw_dir)


if __name__ == "__main__":
    main()
