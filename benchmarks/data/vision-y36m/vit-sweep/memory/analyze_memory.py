"""Analyze diagnostic memory peaks, OLS fits vs 799.5 KiB/image theory, and batch 128 results."""

import json
from pathlib import Path
import re
import statistics

import numpy as np


HERE = Path(__file__).resolve().parent


def ols_fit(xs, ys):
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    A = np.vstack([np.ones_like(x), x]).T
    fixed, slope = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = fixed + slope * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "fixed_mib": float(fixed),
        "slope_mib_per_image": float(slope),
        "slope_kib_per_image": float(slope * 1024.0),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0,
    }


def extract_transient_b(label):
    cfg = HERE / "raw" / f"{label}-executable-configurations.mlir"
    text = cfg.read_text(encoding="utf-8")
    vals = sorted({int(m) for m in re.findall(r"!stream\.resource<transient>\{%c(\d+)\}", text)}, reverse=True)
    return vals[0]


def main():
    peaks = json.loads((HERE / "peaks_24steps.json").read_text(encoding="utf-8"))
    b128 = json.loads((HERE / "batch128.json").read_text(encoding="utf-8"))

    rows = peaks["rows_24steps"]
    batches = [16, 32, 64]
    decomp = []
    for r in rows:
        b = r["batch"]
        trans_b = extract_transient_b(r["label"])
        inputs_24_b = 24 * (b * 3072 + b * 4)
        outputs_24_b = 24 * 848960
        const_b = 4
        hal_b = r["iree_allocator"]["device_bytes_peak"]
        vk_b = r["vk_ledger"]["peak_bytes"]
        smaps_kb = r["smaps_mali"]["peak_size_kb"]
        gfx_kb = r["dumpsys_meminfo"]["peak_graphics_kb"]
        assert hal_b == vk_b == trans_b + inputs_24_b + outputs_24_b + const_b
        assert abs(peaks["peaks_mib"]["compiler_transient"][str(b)] - trans_b / (1024**2)) < 1e-9
        decomp.append(
            {
                "batch": b,
                "hal_fixed_bytes": hal_b,
                "vk_ledger_bytes": vk_b,
                "hal_fixed_mib": hal_b / (1024**2),
                "vk_ledger_mib": vk_b / (1024**2),
                "smaps_mali_mib": smaps_kb / 1024.0,
                "dumpsys_graphics_mib": gfx_kb / 1024.0,
                "driver_overhead_smaps_mib": smaps_kb / 1024.0 - hal_b / (1024**2),
                "driver_overhead_gfx_mib": gfx_kb / 1024.0 - hal_b / (1024**2),
                "transient_bytes": trans_b,
                "transient_mib": trans_b / (1024**2),
                "inputs_24_bytes": inputs_24_b,
                "inputs_24_mib": inputs_24_b / (1024**2),
                "outputs_24_bytes": outputs_24_b,
                "outputs_24_mib": outputs_24_b / (1024**2),
                "constant_bytes": const_b,
            }
        )

    fits = {
        "hal_vk": ols_fit(batches, [d["hal_fixed_mib"] for d in decomp]),
        "smaps_mali": ols_fit(batches, [d["smaps_mali_mib"] for d in decomp]),
        "dumpsys_graphics": ols_fit(batches, [d["dumpsys_graphics_mib"] for d in decomp]),
        "compiler_transient_only": ols_fit(batches, [d["transient_mib"] for d in decomp]),
        "inputs_24_only": ols_fit(batches, [d["inputs_24_mib"] for d in decomp]),
    }
    pred_b128 = {k: v["fixed_mib"] + 128 * v["slope_mib_per_image"] for k, v in fits.items()}

    cap_m = b128["cap_mixed_diag"]
    cap_f = b128["cap_fp32_diag"]
    b128_mem = {}
    for name, c in (("mixed", cap_m), ("fp32", cap_f)):
        trans_b = extract_transient_b(c["label"])
        inputs_24_b = 24 * (128 * 3072 + 128 * 4)
        outputs_24_b = 24 * 848960
        hal_b = c["iree_allocator"]["device_bytes_peak"]
        vk_b = c["vk_ledger"]["peak_bytes"]
        assert hal_b == vk_b == trans_b + inputs_24_b + outputs_24_b + 4
        b128_mem[name] = {
            "hal_fixed_mib": hal_b / (1024**2),
            "vk_ledger_mib": vk_b / (1024**2),
            "smaps_mali_mib": c["smaps_mali"]["peak_size_kb"] / 1024.0,
            "dumpsys_graphics_mib": c["dumpsys_meminfo"]["peak_graphics_kb"] / 1024.0,
            "transient_mib": trans_b / (1024**2),
            "inputs_24_mib": inputs_24_b / (1024**2),
            "outputs_24_mib": outputs_24_b / (1024**2),
        }

    timed_by_case = {}
    for case in b128["cases"]:
        runs = [r for r in b128["timed"] if r["case"] == case]
        timed_by_case[case] = {
            "runs_img_s": [r["examples_per_s"] for r in runs],
            "runs_train_s": [r["train_s"] for r in runs],
            "median_img_s": statistics.median(r["examples_per_s"] for r in runs),
        }

    summary = {
        "decomposition_16_32_64": decomp,
        "fits_16_32_64": fits,
        "theoretical_saved_activations_kib_per_image": 799.5,
        "predicted_b128_mixed_mib": pred_b128,
        "actual_b128_24steps_memory": b128_mem,
        "batch128_sweep": {
            "fits": True,
            "steps": b128["steps"],
            "fastest_cpu_case": b128["fastest_cpu_case"],
            "timed_by_case": timed_by_case,
            "mali_mixed_over_cpu": b128["mali_mixed_over_cpu"],
            "mali_fp32_over_cpu": b128["mali_fp32_over_cpu"],
            "controls_cpu_fp32_b8": {
                "runs_img_s": [c["examples_per_s"] for c in b128["controls_cpu_fp32_b8"]],
                "median_img_s": b128["control_median_img_s"],
                "range_pct_of_median": b128["control_range_pct_of_median"],
            },
            "all_24_step_checks_pass": all(
                v["checks"]["cpu_fp32"]["pass"] and v["checks"]["cpu_same_precision"]["pass"]
                for v in b128["checks_24"].values()
            ),
        },
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
