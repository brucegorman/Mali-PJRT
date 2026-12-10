"""Measure actual Tiny ViT Mali memory peaks (b16/b32/b64), fit linear model, and test batch 128."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import statistics
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SWEEP_DIR = HERE.parent
BENCH = HERE.parents[3]
ROOT = HERE.parents[4]

sys.path.insert(0, str(BENCH))
from run_vision_y36m import LOSS_ATOL, LOSS_RTOL, WEIGHT_RELATIVE_L2, adb, shell, thermal, wait_cool, write_json

sys.path.insert(0, str(SWEEP_DIR))
from collect import compile_phase

sys.path.insert(0, str(HERE))
from build_memory_diagnostic import main as build_diag


COOLDOWN = 20
MAX_START_C = 38


def lines_with(text, prefix):
    return [json.loads(line.removeprefix(prefix)) for line in text.splitlines() if line.startswith(prefix)]


def replay_vk_trace(text):
    live = 0
    peak = 0
    sizes = {}
    alloc_events = []
    free_count = 0
    for line in text.splitlines():
        if line.startswith("MALI_VK_ALLOC "):
            _, ptr, sz_s, mem_type_s = line.split()
            sz = int(sz_s)
            sizes[ptr] = sz
            live += sz
            if live > peak:
                peak = live
            alloc_events.append((sz, int(mem_type_s)))
        elif line.startswith("MALI_VK_FREE "):
            _, ptr = line.split()
            sz = sizes.pop(ptr, None)
            if sz is not None:
                live -= sz
                free_count += 1
    by_size = {}
    for sz, mtype in alloc_events:
        by_size.setdefault((sz, mtype), 0)
        by_size[(sz, mtype)] += 1
    return {
        "replayed_live_bytes_at_exit": live,
        "replayed_peak_bytes": peak,
        "replayed_alloc_count": len(alloc_events),
        "replayed_free_count": free_count,
        "allocation_histogram": [
            {"bytes": sz, "memory_type": mtype, "count": cnt}
            for (sz, mtype), cnt in sorted(by_size.items(), key=lambda kv: (-kv[0][0], kv[0][1]))
        ],
    }


def extract_transient_bytes(config_path):
    text = config_path.read_text(encoding="utf-8")
    matches = re.findall(r"!stream\.resource<transient>\{%c(\d+)\}", text)
    return sorted({int(m) for m in matches}, reverse=True)


def stage(phone_dir):
    diag_local = ROOT / "build/vit-memory/diag-pjrt"
    if not (diag_local / "mali_worker").is_file():
        build_diag()
    diag_remote = phone_dir / "memory-diag-pjrt"
    mem_remote = phone_dir / "vit-memory"
    shell("mkdir", "-p", diag_remote, mem_remote, phone_dir / "vit-sweep")
    adb("push", str(diag_local) + "/.", str(diag_remote))
    shell("chmod", "+x", diag_remote / "mali_worker", diag_remote / "iree-lld.sh")
    adb("push", HERE / "memory_trial.py", mem_remote / "memory_trial.py")
    return diag_remote, mem_remote


def run_diag_trial(phone_dir, diag_remote, mem_remote, raw_dir, batch, precision="mixed", steps=24, *, label=None, sample_memory=True, audit_trace=True):
    label = label or f"diag-b{batch}-{precision}-s{steps}"
    out_json = raw_dir / f"{label}.json"
    log_path = raw_dir / f"{label}.log"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    before = wait_cool(COOLDOWN, MAX_START_C)
    meminfo_before = shell("cat", "/proc/meminfo")
    ckpt_remote = mem_remote / f"{label}.npy"
    mlir_remote = mem_remote / f"{label}.mlir"
    cmd = [
        "env",
        "MALI_ALLOCATOR_STATS=1",
        f"MALI_AUDIT_MEMORY={'trace' if audit_trace else '1'}",
        "MALI_IREE_TUNING_SPEC=",
        "sh",
        diag_remote / "run_on_phone.sh",
        "--python",
        mem_remote / "memory_trial.py",
        "--platform",
        "mali",
        "--precision",
        precision,
        "--data",
        phone_dir / "cifar10",
        "--checkpoint",
        ckpt_remote,
        "--batch",
        str(batch),
        "--steps",
        str(steps),
        "--eval-examples",
        "128",
        "--eval-batch",
        "8",
        "--stablehlo",
        mlir_remote,
    ]
    if sample_memory:
        cmd.append("--sample-memory")

    print(f"Running {label} at GPU={before['celsius']['GPU']:.2f} C", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=1200)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    after = thermal()
    meminfo_after = shell("cat", "/proc/meminfo")

    results = lines_with(text, "VISION_RESULT ")
    alloc_stats = lines_with(text, "MALI_ALLOCATOR_STATS ")
    vk_ledgers = lines_with(text, "MALI_VK_LEDGER ")
    if proc.returncode != 0 or len(results) != 1:
        failure = {
            "label": label,
            "batch": batch,
            "precision": precision,
            "steps": steps,
            "returncode": proc.returncode,
            "thermal_before": before,
            "thermal_after": after,
            "meminfo_before": meminfo_before,
            "meminfo_after": meminfo_after,
            "allocator_stats": alloc_stats,
            "vk_ledger": vk_ledgers,
            "replay": replay_vk_trace(text) if audit_trace else None,
            "log_tail": text.splitlines()[-60:],
        }
        write_json(raw_dir / f"{label}-failure.json", failure)
        return failure

    row = results[0]
    adb("pull", mlir_remote, raw_dir / f"{label}.mlir")
    adb("pull", ckpt_remote, raw_dir / f"{label}.npy")
    cfg_args = argparse.Namespace(phone_dir=phone_dir, scratch=raw_dir)
    cfg_path = compile_phase(cfg_args, raw_dir / f"{label}.mlir", "executable-configurations")
    transient = extract_transient_bytes(cfg_path)
    replay = replay_vk_trace(text) if audit_trace else None

    row.update(
        label=label,
        error=None,
        thermal_before=before,
        thermal_after=after,
        meminfo_before=meminfo_before,
        meminfo_after=meminfo_after,
        iree_allocator=next((a for a in alloc_stats if a), None),
        vk_ledger=next((v for v in vk_ledgers if v), None),
        vk_trace_replay=replay,
        compiler_transient_bytes=transient,
    )
    write_json(out_json, row)
    hal_mib = row["iree_allocator"]["device_bytes_peak"] / (1024**2)
    vk_mib = row["vk_ledger"]["peak_bytes"] / (1024**2)
    smaps_mib = row["smaps_mali"]["peak_size_kb"] / 1024 if row.get("smaps_mali") else 0.0
    gfx_mib = (row["dumpsys_meminfo"]["peak_graphics_kb"] / 1024) if (row.get("dumpsys_meminfo") and row["dumpsys_meminfo"]["peak_graphics_kb"] is not None) else None
    print(
        f"{label}: train_s={row['train_s']:.3f}s, HAL_peak={hal_mib:.2f} MiB, "
        f"VK_ledger_peak={vk_mib:.2f} MiB, smaps_mali_peak={smaps_mib:.2f} MiB, "
        f"dumpsys_gfx_peak={f'{gfx_mib:.2f} MiB' if gfx_mib is not None else 'N/A'}",
        flush=True,
    )
    return row


def ols_fit(xs, ys):
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    A = np.vstack([np.ones_like(x), x]).T
    fixed, slope = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = fixed + slope * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {"fixed_mib": float(fixed), "slope_mib_per_image": float(slope), "slope_kib_per_image": float(slope * 1024.0), "r2": r2}


def run_peaks(phone_dir, diag_remote, mem_remote, raw_dir):
    rows = []
    for batch in (16, 32, 64):
        r = run_diag_trial(phone_dir, diag_remote, mem_remote, raw_dir, batch, "mixed", 24)
        if r.get("error") is not None or "iree_allocator" not in r:
            raise RuntimeError(f"Unexpected failure at batch {batch}: {r}")
        rows.append(r)

    # Check if dumpsys meminfo caught the transient jump for every batch; if not, run an 80-step meminfo catch probe.
    meminfo_probes = {}
    for r in rows:
        b = r["batch"]
        gfx_peak = r["dumpsys_meminfo"]["peak_graphics_kb"]
        smaps_peak = r["smaps_mali"]["peak_size_kb"]
        if gfx_peak is None or gfx_peak < smaps_peak * 0.90:
            probe = run_diag_trial(
                phone_dir, diag_remote, mem_remote, raw_dir, b, "mixed", 80,
                label=f"meminfo-probe-b{b}-mixed-s80", sample_memory=True, audit_trace=False,
            )
            meminfo_probes[str(b)] = probe

    batches = [r["batch"] for r in rows]
    hal_mibs = [r["iree_allocator"]["device_bytes_peak"] / (1024**2) for r in rows]
    vk_mibs = [r["vk_ledger"]["peak_bytes"] / (1024**2) for r in rows]
    smaps_mibs = [r["smaps_mali"]["peak_size_kb"] / 1024.0 for r in rows]
    gfx_mibs = []
    for r in rows:
        b = str(r["batch"])
        g24 = r["dumpsys_meminfo"]["peak_graphics_kb"]
        gp = meminfo_probes[b]["dumpsys_meminfo"]["peak_graphics_kb"] if b in meminfo_probes else None
        best = max(v for v in (g24, gp) if v is not None)
        gfx_mibs.append(best / 1024.0)
    trans_mibs = [r["compiler_transient_bytes"][0] / (1024**2) for r in rows]

    fits = {
        "hal_fixed": ols_fit(batches, hal_mibs),
        "vk_ledger": ols_fit(batches, vk_mibs),
        "smaps_mali": ols_fit(batches, smaps_mibs),
        "dumpsys_graphics": ols_fit(batches, gfx_mibs),
        "compiler_transient_only": ols_fit(batches, trans_mibs),
    }
    pred_b128 = {k: v["fixed_mib"] + 128 * v["slope_mib_per_image"] for k, v in fits.items()}
    summary = {
        "batches": batches,
        "peaks_mib": {
            "hal_fixed": dict(zip(batches, hal_mibs)),
            "vk_ledger": dict(zip(batches, vk_mibs)),
            "smaps_mali": dict(zip(batches, smaps_mibs)),
            "dumpsys_graphics": dict(zip(batches, gfx_mibs)),
            "compiler_transient": dict(zip(batches, trans_mibs)),
        },
        "fits": fits,
        "predicted_b128_mixed_mib": pred_b128,
        "rows_24steps": rows,
        "meminfo_probes": meminfo_probes,
    }
    write_json(HERE / "peaks_24steps.json", summary)
    print("FITS:", json.dumps(fits, indent=2), flush=True)
    print("PREDICTED b128 mixed (MiB):", json.dumps(pred_b128, indent=2), flush=True)
    return summary


def run_formal_trial(phone_dir, mem_remote, raw_dir, batch, steps, case, label):
    out_json = raw_dir / f"{label}.json"
    log_path = raw_dir / f"{label}.log"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    before = wait_cool(COOLDOWN, MAX_START_C)
    meminfo_before = shell("cat", "/proc/meminfo")
    platform, precision = case.split("-")
    package = phone_dir / "pjrt"
    ckpt_remote = mem_remote / f"{label}.npy"
    cmd = [
        "env",
        "MALI_ALLOCATOR_STATS=1",
        "MALI_IREE_TUNING_SPEC=",
        "sh",
        package / "run_on_phone.sh",
        "--python" if platform == "mali" else "--script",
        phone_dir / "vision_trial.py",
        "--model",
        "tiny-vit",
        "--batch",
        str(batch),
        "--platform",
        platform,
        "--precision",
        precision,
        "--data",
        phone_dir / "cifar10",
        "--checkpoint",
        ckpt_remote,
        "--steps",
        str(steps),
        "--eval-examples",
        "128",
        "--eval-batch",
        "8",
    ]
    print(f"Run {label} at GPU={before['celsius']['GPU']:.2f} C", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(["adb", "shell", "-T", shlex.join(map(str, cmd))], stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    after = thermal()
    meminfo_after = shell("cat", "/proc/meminfo")

    records = lines_with(text, "VISION_RESULT ")
    alloc = lines_with(text, "MALI_ALLOCATOR_STATS ")
    if proc.returncode != 0 or len(records) != 1 or (platform == "mali" and not any(alloc)):
        failure = {
            "label": label,
            "case": case,
            "batch": batch,
            "steps": steps,
            "returncode": proc.returncode,
            "thermal_before": before,
            "thermal_after": after,
            "meminfo_before": meminfo_before,
            "meminfo_after": meminfo_after,
            "allocator_records": alloc,
            "log_tail": text.splitlines()[-60:],
        }
        write_json(raw_dir / f"{label}-failure.json", failure)
        return {"error": f"returncode={proc.returncode}", **failure}

    row = records[0]
    row.update(
        label=label,
        case=case,
        error=None,
        thermal_before=before,
        thermal_after=after,
        iree_allocator=next((a for a in alloc if a), None),
    )
    if steps == 24:
        adb("pull", ckpt_remote, raw_dir / f"{label}.npy")
    write_json(out_json, row)
    print(f"{label}: train_s={row['train_s']:.3f}s, {row['examples_per_s']:.2f} img/s", flush=True)
    return row


def check_numeric(raw_dir, candidate, reference):
    x = np.load(raw_dir / f"{candidate['label']}.npy", allow_pickle=False).astype(np.float64)
    y = np.load(raw_dir / f"{reference['label']}.npy", allow_pickle=False).astype(np.float64)
    dx = x - y
    num, den = float(dx @ dx), float(y @ y)
    l2 = (num / den) ** 0.5
    loss = np.asarray(candidate["training_loss"])
    exp = np.asarray(reference["training_loss"])
    return {
        "reference": reference["label"],
        "max_abs_loss_difference": float(np.max(np.abs(loss - exp))),
        "checkpoint_relative_l2": l2,
        "pass": bool(np.allclose(loss, exp, atol=LOSS_ATOL, rtol=LOSS_RTOL) and l2 <= WEIGHT_RELATIVE_L2),
    }


def run_b128(phone_dir, diag_remote, mem_remote, raw_dir):
    # Push latest vision_trial.py & vision_models.py check (already on phone, keep untouched)
    # 1) Diagnostic 24-step memory probes for batch 128 (mixed & fp32)
    cap_mixed = run_diag_trial(phone_dir, diag_remote, mem_remote, raw_dir, 128, "mixed", 24, label="cap-b128-mali-mixed-s24")
    cap_fp32 = run_diag_trial(phone_dir, diag_remote, mem_remote, raw_dir, 128, "fp32", 24, label="cap-b128-mali-fp32-s24")
    if cap_mixed.get("error") is not None or cap_fp32.get("error") is not None:
        out = {"fits": False, "cap_mixed": cap_mixed, "cap_fp32": cap_fp32}
        write_json(HERE / "batch128.json", out)
        return out

    # 2) Determine fastest CPU config at batch 128 (24-step check gives cpu-fp32 vs cpu-mixed speed & numeric references)
    cpu_fp32_24 = run_formal_trial(phone_dir, mem_remote, raw_dir, 128, 24, "cpu-fp32", "check-b128-cpu-fp32")
    cpu_mixed_24 = run_formal_trial(phone_dir, mem_remote, raw_dir, 128, 24, "cpu-mixed", "check-b128-cpu-mixed")
    mali_fp32_24 = run_formal_trial(phone_dir, mem_remote, raw_dir, 128, 24, "mali-fp32", "check-b128-mali-fp32")
    mali_mixed_24 = run_formal_trial(phone_dir, mem_remote, raw_dir, 128, 24, "mali-mixed", "check-b128-mali-mixed")
    checks_24 = {"cpu-fp32": cpu_fp32_24, "cpu-mixed": cpu_mixed_24, "mali-fp32": mali_fp32_24, "mali-mixed": mali_mixed_24}
    for case, cand in checks_24.items():
        if cand.get("error") is None:
            cand["checks"] = {
                "cpu_fp32": check_numeric(raw_dir, cand, cpu_fp32_24),
                "cpu_same_precision": check_numeric(raw_dir, cand, checks_24[f"cpu-{cand['precision']}"]),
            }

    best_cpu_case = "cpu-fp32" if cpu_fp32_24["examples_per_s"] >= cpu_mixed_24["examples_per_s"] else "cpu-mixed"
    # Choose steps so every case has train_s >= 10s (and check cpu separately if needed, wait: in sweep.py all cases in a batch share the SAME step count!)
    # Use fastest case (mali-mixed) to size step_count >= 11s:
    est_steps = max(55, int(14.0 * mali_mixed_24["examples_per_s"] / 128) + 1)
    cases = [best_cpu_case, "mali-fp32", "mali-mixed"]

    controls = []
    timed = []
    rejected = []
    step_count = est_steps
    for repeat in range(1, 4):
        ctrl = run_formal_trial(phone_dir, mem_remote, raw_dir, 8, 180, "cpu-fp32", f"b128-control-r{repeat}")
        controls.append(ctrl)
        offset = (repeat - 1) % len(cases)
        order = cases[offset:] + cases[:offset]
        for case in order:
            row = run_formal_trial(phone_dir, mem_remote, raw_dir, 128, step_count, case, f"timed-b128-s{step_count}-{case}-r{repeat}")
            if row.get("error") is not None:
                out = {"fits": False, "failed_at": row, "cap_mixed": cap_mixed, "cap_fp32": cap_fp32}
                write_json(HERE / "batch128.json", out)
                return out
            if row["train_s"] < 10.0:
                rejected.append(row)
                raise RuntimeError(f"Window < 10s for {row['label']}: {row['train_s']}s; bump steps and rerun")
            timed.append(row)

    medians = {c: statistics.median(r["examples_per_s"] for r in timed if r["case"] == c) for c in cases}
    ctrl_vals = [c["examples_per_s"] for c in controls]
    out = {
        "fits": True,
        "batch": 128,
        "steps": step_count,
        "fastest_cpu_case": best_cpu_case,
        "cases": cases,
        "cap_mixed_diag": cap_mixed,
        "cap_fp32_diag": cap_fp32,
        "checks_24": checks_24,
        "controls_cpu_fp32_b8": controls,
        "control_median_img_s": statistics.median(ctrl_vals),
        "control_range_pct_of_median": 100.0 * (max(ctrl_vals) - min(ctrl_vals)) / statistics.median(ctrl_vals),
        "timed": timed,
        "medians_img_s": medians,
        "mali_mixed_over_cpu": medians["mali-mixed"] / medians[best_cpu_case],
        "mali_fp32_over_cpu": medians["mali-fp32"] / medians[best_cpu_case],
    }
    write_json(HERE / "batch128.json", out)
    print("BATCH 128 MEDIANS:", json.dumps(medians, indent=2), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phone-dir", type=PurePosixPath, default=PurePosixPath((ROOT / "build/vision-phone-dir.txt").read_text().strip()))
    parser.add_argument("--only", choices=("peaks", "b128", "all"), default="peaks")
    args = parser.parse_args()

    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    diag_remote, mem_remote = stage(args.phone_dir)

    if args.only in ("peaks", "all"):
        run_peaks(args.phone_dir, diag_remote, mem_remote, raw_dir)
    if args.only in ("b128", "all"):
        run_b128(args.phone_dir, diag_remote, mem_remote, raw_dir)


if __name__ == "__main__":
    main()
