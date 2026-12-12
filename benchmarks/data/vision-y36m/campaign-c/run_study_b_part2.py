"""Study B Part 2: Measure GPU active cycles and active-cycle rate in base vs packed Tiny ViT b64 mixed (off & detail) plus compiler/IR buffer provenance."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import re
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
            bins.append({
                "dt_s": bin_dt,
                "gpu_active_cycles": r["gpu_active_cycles"],
                "core_active_cycles": r["core_active_cycles"],
                "gpu_active_cycle_rate_mcycles_per_s": r["gpu_active_cycles"] / bin_dt / 1e6,
                "fma_util_pct": r["fma_util_pct"],
            })
    active_mhz = sorted(b["gpu_active_cycle_rate_mcycles_per_s"] for b in bins if b["gpu_active_cycle_rate_mcycles_per_s"] >= 100.0)
    return {
        "window_boot_s": dt,
        "gpu_active_cycles": gpu_cycles,
        "core_active_cycles": core_cycles,
        "gpu_active_cycle_rate_mcycles_per_s_over_window": gpu_cycles / dt / 1e6,
        "core_active_cycle_rate_mcycles_per_s_over_window": core_cycles / dt / 1e6,
        "bin_count": len(bins),
        "active_bin_count": len(active_mhz),
        "active_bin_gpu_cycle_rate_mcycles_per_s_median": median(active_mhz) if active_mhz else None,
        "active_bin_gpu_cycle_rate_mcycles_per_s_min": min(active_mhz) if active_mhz else None,
        "active_bin_gpu_cycle_rate_mcycles_per_s_max": max(active_mhz) if active_mhz else None,
        "core_over_gpu_ratio": core_cycles / gpu_cycles if gpu_cycles else None,
        "fma_util_pct_core_weighted": (
            sum(r["fma_util_pct"] * r["core_active_cycles"] for r in segment) / core_cycles if core_cycles else None
        ),
    }


def run_trial(phone_dir, remote, raw_dir, label, *, packed, steps, detail=False, interval_ms=100, allow_anomaly_retry=True):
    def execute_fn(lbl, before_bundle):
        csv_local = raw_dir / f"{lbl}-counters.csv"
        log_path = raw_dir / f"{lbl}.log"
        pkg = "followup-pjrt" if detail else "pjrt"
        flags = ["MALI_ALLOCATOR_STATS=1", "MALI_IREE_TUNING_SPEC="]
        if detail:
            flags.append("MALI_VULKAN_TIMESTAMPS=detail")
        remote_csv = remote / f"{lbl}-counters.csv"
        remote_ckpt = remote / f"{lbl}.npy"
        cmd = [
            "env", *flags, "sh", phone_dir / pkg / "run_on_phone.sh",
            "--python", remote / "campaign_vision_trial.py",
            "--model", "tiny-vit", "--platform", "mali", "--precision", "mixed",
            "--data", phone_dir / "cifar10", "--checkpoint", remote_ckpt,
            "--batch", "64", "--steps", str(steps),
            "--eval-examples", "8", "--eval-batch", "8",
            "--sampler", phone_dir / "vit-frequency/gpu_freq_sampler",
            "--counters-out", remote_csv, "--interval-ms", str(interval_ms),
            "--bg-monitor", "--bg-interval-s", "1.0",
        ]
        if packed:
            cmd.append("--vit-pack-dx")
        if detail:
            cmd.append("--profile-dispatches")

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
        adb("pull", remote_csv, csv_local)
        counters = slice_window(parse_csv_rows(csv_local), "train_start", "train_end")
        row.update(
            label=lbl,
            packed=packed,
            detail=detail,
            counters=counters,
            gpu_active_cycle_rate_mcycles_per_s_over_train=counters["gpu_active_cycles"] / row["train_s"] / 1e6,
            gpu_active_cycles_per_step=counters["gpu_active_cycles"] / steps,
            core_active_cycles_per_step=counters["core_active_cycles"] / steps,
        )
        if detail:
            step_gpu_ns = []
            cur_ns = 0
            in_step = False
            for line in text.splitlines():
                if line.startswith("RESNET_BEGIN "):
                    in_step = True
                    cur_ns = 0
                elif in_step and line.startswith("MALI_TIMESTAMPS "):
                    parts = list(map(int, line.split()[1:]))
                    cur_ns += parts[3] + parts[4]
                elif in_step and line.startswith("RESNET_END "):
                    step_gpu_ns.append(cur_ns)
                    in_step = False
            if step_gpu_ns:
                row["detail_step_gpu_ms_median"] = median(x / 1e6 for x in step_gpu_ns)
                row["detail_gpu_total_s"] = sum(step_gpu_ns) / 1e9
                row["gpu_active_cycle_rate_mcycles_per_s_over_detail_gpu_time"] = counters["gpu_active_cycles"] / row["detail_gpu_total_s"] / 1e6
        return row

    row = run_controlled_attempt(
        raw_dir, label, execute_fn, cooldown=COOLDOWN, max_start_c=MAX_START_C, allow_anomaly_retry=allow_anomaly_retry
    )
    counters = row["counters"]
    bg_s = f", bg={row['bg_during']['bg_cpu_mean_pct']:.1f}%/{row['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}%"
    print(
        f"  {label}: {row['train_s']*1000/steps:.2f} ms/step, "
        f"active_Mcycles/s={row['gpu_active_cycle_rate_mcycles_per_s_over_train']:.1f}, "
        f"bin_med={counters['active_bin_gpu_cycle_rate_mcycles_per_s_median']:.1f}, "
        f"gpu_cy/step={row['gpu_active_cycles_per_step']/1e6:.2f}M, fma={counters['fma_util_pct_core_weighted']:.1f}%{bg_s}",
        flush=True,
    )
    return row


def inspect_ir_buffer_provenance(phone_dir, remote, raw_dir):
    out_json = HERE / "study_b_ir_provenance.json"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    results = {}
    for side, packed in (("base", False), ("packed", True)):
        shlo_remote = remote / f"studyB-{side}-stablehlo.mlir"
        stream_remote = remote / f"studyB-{side}-stream.mlir"
        hal_remote = remote / f"studyB-{side}-hal.mlir"
        shlo_local = raw_dir / f"studyB-{side}-stablehlo.mlir"
        stream_local = raw_dir / f"studyB-{side}-stream.mlir"
        hal_local = raw_dir / f"studyB-{side}-hal.mlir"

        if not shlo_local.exists():
            cmd = [
                "env", "MALI_IREE_TUNING_SPEC=", "sh", phone_dir / "pjrt/run_on_phone.sh",
                "--python", remote / "campaign_vision_trial.py",
                "--model", "tiny-vit", "--platform", "mali", "--precision", "mixed",
                "--data", phone_dir / "cifar10", "--checkpoint", remote / f"studyB-{side}-ir.npy",
                "--batch", "64", "--steps", "2", "--eval-examples", "8", "--eval-batch", "8",
                "--stablehlo", shlo_remote,
            ]
            if packed:
                cmd.append("--vit-pack-dx")
            shell(*cmd)
            adb("pull", shlo_remote, shlo_local)

        iree_compile = phone_dir / "site-packages/iree/compiler/_mlir_libs/iree-compile"
        glibc_ld = phone_dir / "glibc/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1"
        glibc_lib = f"{phone_dir}/glibc/usr/lib/aarch64-linux-gnu:{phone_dir}/python/lib"
        for phase, rpath, lpath in (("stream", stream_remote, stream_local), ("hal", hal_remote, hal_local)):
            if not lpath.exists():
                shell(
                    "env",
                    f"MALI_GLIBC_LOADER={glibc_ld}",
                    f"MALI_GLIBC_LIBRARIES={glibc_lib}",
                    f"MALI_IREE_COMPILER={iree_compile}",
                    f"IREE_LLVM_EMBEDDED_LINKER_PATH={phone_dir / 'pjrt/iree-lld.sh'}",
                    f"TMPDIR={phone_dir / 'tmp'}",
                    glibc_ld, "--library-path", glibc_lib,
                    iree_compile,
                    shlo_remote,
                    "--iree-input-type=stablehlo",
                    "--iree-hal-target-device=vulkan",
                    "--iree-vulkan-target=mali-g57",
                    f"--compile-to={phase}",
                    "-o", rpath,
                )
                adb("pull", rpath, lpath)

        # Parse stream IR for main_dispatch_..._matmul_192x64x4096_f32xf16xf32
        stream_text = stream_local.read_text(encoding="utf-8", errors="replace")
        hal_text = hal_local.read_text(encoding="utf-8", errors="replace")
        dispatch_calls = []
        for line in stream_text.splitlines():
            if "192x64x4096" in line and "stream.cmd.dispatch" in line:
                dispatch_calls.append(line.strip())
        hal_dispatches = []
        for line in hal_text.splitlines():
            if "192x64x4096" in line and ("hal.command_buffer.dispatch" in line or "stream.cmd.dispatch" in line):
                hal_dispatches.append(line.strip())
        # Also locate the subspan/alloca/binding sizes around 192x64x4096 inside stream_text
        results[side] = {
            "stream_dispatch_lines": dispatch_calls,
            "hal_dispatch_lines": hal_dispatches,
        }

    write_json(out_json, results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()

    init_campaign_device_state()
    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote = args.phone_dir / "campaign-c"
    shell("mkdir", "-p", remote)
    adb("push", HERE / "campaign_vision_trial.py", remote / "campaign_vision_trial.py")

    # 1. Off mode ABBA (3 pairs = 6 base + 6 packed at steps=64 or steps=125? Keep >=10s: packed is 289ms/step -> steps=65 is ~18.8s packed and ~9.5s base, so steps=80 gives ~11.8s base and ~23.1s packed -> >=10s for BOTH!)
    off_trials = []
    seq = (("base", False), ("packed", True), ("packed", True), ("base", False))
    for p in range(1, (args.pairs + 1) // 2 + 1) if args.pairs > 1 else [1]:
        # Wait: run args.pairs pairs of (base, packed) in ABBA/BAAB or args.pairs*2 trials? Run 2 ABBA quartets if pairs==3? Better: exact args.pairs ABBA pairs -> let's do 2 ABBA quartets (4 base + 4 packed) for formal off-mode!
        pass

    # Clean alternating paired sequence of length 2*args.pairs: e.g. for pairs=3 -> base, packed, packed, base, base, packed (3 base, 3 packed)
    order = []
    for i in range(args.pairs):
        if i % 2 == 0:
            order.extend([(i + 1, "base", False), (i + 1, "packed", True)])
        else:
            order.extend([(i + 1, "packed", True), (i + 1, "base", False)])

    for idx, (pair_id, side, packed) in enumerate(order, 1):
        row = run_trial(args.phone_dir, remote, raw_dir, f"studyB-off-{side}-p{pair_id}", packed=packed, steps=80, detail=False, interval_ms=100)
        row["pair"] = pair_id
        off_trials.append(row)

    # 2. Detail mode with HWCPipe (1 ABBA quartet = 2 base + 2 packed, steps=25 so wall+counters+bg cover ~3.7-8.3s cleanly)
    detail_trials = []
    for i, (side, packed) in enumerate((("base", False), ("packed", True), ("packed", True), ("base", False)), 1):
        row = run_trial(args.phone_dir, remote, raw_dir, f"studyB-detail-{side}-r{i}", packed=packed, steps=25, detail=True, interval_ms=50)
        detail_trials.append(row)

    # 3. Inspect IR buffer provenance for 192x64x4096
    ir_prov = inspect_ir_buffer_provenance(args.phone_dir, remote, raw_dir)

    summary = {}
    for mode_name, rows in (("off", off_trials), ("detail", detail_trials)):
        summary[mode_name] = {}
        for side in ("base", "packed"):
            sub = [r for r in rows if (r["packed"] == (side == "packed"))]
            summary[mode_name][side] = {
                "ms_per_step_median": median(r["train_s"] * 1000.0 / r["steps"] for r in sub),
                "gpu_active_cycle_rate_mcycles_per_s_median": median(r["gpu_active_cycle_rate_mcycles_per_s_over_train"] for r in sub),
                "active_bin_gpu_cycle_rate_mcycles_per_s_median": median(r["counters"]["active_bin_gpu_cycle_rate_mcycles_per_s_median"] for r in sub),
                "gpu_active_cycles_per_step_median": median(r["gpu_active_cycles_per_step"] for r in sub),
                "core_active_cycles_per_step_median": median(r["core_active_cycles_per_step"] for r in sub),
                "fma_util_pct_median": median(r["counters"]["fma_util_pct_core_weighted"] for r in sub),
            }

    out = {"study": "B_part2_active_cycles_and_rates", "summary": summary, "off_trials": off_trials, "detail_trials": detail_trials, "ir_provenance": ir_prov}
    write_json(HERE / "study_b_part2_results.json", out)
    print("STUDY B PART 2 SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
