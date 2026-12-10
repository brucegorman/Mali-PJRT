"""Analyze HWCPipe GPU_ACTIVE frequency experiments for ViT b64/b16 and 1 KiB N=400."""

import csv
import json
import math
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent


def pearson_r(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = sum((x - mx) ** 2 for x in xs)
    deny = sum((y - my) ** 2 for y in ys)
    if denx == 0 or deny == 0:
        return 0.0
    return num / math.sqrt(denx * deny)


def linear_fit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    intercept = my - slope * mx
    return slope, intercept


def spread_stats(vals):
    mn, mx = min(vals), max(vals)
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    stdev = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "min": mn,
        "max": mx,
        "median": med,
        "mean": mean,
        "stdev": stdev,
        "cv_pct": 100.0 * stdev / mean,
        "range_over_min_pct": 100.0 * (mx - mn) / mn,
        "range_over_med_pct": 100.0 * (mx - mn) / med,
    }


def analyze_vit(batch):
    path = HERE / f"vit_b{batch}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    trials = d["trials"]
    rows = []
    for t in trials:
        c = t["counters"]
        csv_path = HERE / "raw" / f"{t['label']}-counters.csv"
        bin_mhz = []
        with csv_path.open(encoding="utf-8") as f:
            in_train = False
            prev_t = None
            for r in csv.DictReader(f):
                if r["kind"] == "MARK" and r["label"] == "train_start":
                    in_train = True
                    prev_t = float(r["boot_s"])
                    continue
                if in_train:
                    now_t = float(r["boot_s"])
                    dt = now_t - prev_t
                    prev_t = now_t
                    if r["kind"] == "BIN" and dt > 0:
                        bin_mhz.append(int(r["gpu_active_cycles"]) / dt / 1e6)
                    if r["kind"] == "MARK" and r["label"] == "train_end":
                        break
        sorted_bins = sorted(bin_mhz)
        q10 = sorted_bins[int(0.1 * (len(sorted_bins) - 1))]
        q50 = statistics.median(sorted_bins)
        q90 = sorted_bins[int(0.9 * (len(sorted_bins) - 1))]
        low_bins = sum(1 for x in bin_mhz if x < 500.0)
        rows.append(
            {
                "label": t["label"],
                "train_s": t["train_s"],
                "img_s": t["examples_per_s"],
                "gpu_active_cycles": c["gpu_active_cycles"],
                "core_active_cycles": c["core_active_cycles"],
                "eff_mhz": t["effective_gpu_mhz_over_train_s"],
                "active_bin_med_mhz": c["active_bin_mhz_median"],
                "active_bin_p90_mhz": c["active_bin_mhz_p90"],
                "all_bin_p10_mhz": q10,
                "all_bin_p50_mhz": q50,
                "all_bin_p90_mhz": q90,
                "low_bins_lt500mhz": low_bins,
                "total_bins": len(bin_mhz),
                "img_per_1e9_cycles": t["steps"] * t["batch"] / (c["gpu_active_cycles"] / 1e9),
                "gpu_temp_before": t["thermal_before"]["celsius"]["GPU"],
                "gpu_temp_after": t["thermal_after"]["celsius"]["GPU"],
                "fma_util_pct": c["fma_util_pct_core_weighted"],
            }
        )

    imgs = [r["img_s"] for r in rows]
    effs = [r["eff_mhz"] for r in rows]
    med_bins = [r["active_bin_med_mhz"] for r in rows]
    p90_bins = [r["active_bin_p90_mhz"] for r in rows]
    t_bef = [r["gpu_temp_before"] for r in rows]
    t_aft = [r["gpu_temp_after"] for r in rows]
    norm_eff = [r["img_s"] / r["eff_mhz"] * statistics.mean(effs) for r in rows]
    norm_bin_med = [r["img_s"] / r["active_bin_med_mhz"] * statistics.mean(med_bins) for r in rows]

    r_eff = pearson_r(effs, imgs)
    r_cycles = pearson_r([r["gpu_active_cycles"] for r in rows], imgs)
    r_bin_med = pearson_r(med_bins, imgs)
    r_bin_p90 = pearson_r(p90_bins, imgs)
    r_tbef = pearson_r(t_bef, imgs)
    r_taft = pearson_r(t_aft, imgs)
    slope_eff, int_eff = linear_fit(effs, imgs)

    return {
        "batch": batch,
        "steps": d["steps"],
        "trials": rows,
        "raw_throughput_stats": spread_stats(imgs),
        "eff_mhz_stats": spread_stats(effs),
        "active_bin_med_mhz_stats": spread_stats(med_bins),
        "normalized_by_eff_mhz_stats": spread_stats(norm_eff),
        "normalized_by_active_bin_med_stats": spread_stats(norm_bin_med),
        "gpu_active_cycles_stats": spread_stats([r["gpu_active_cycles"] for r in rows]),
        "correlations": {
            "pearson_r_img_vs_eff_mhz": r_eff,
            "r2_img_vs_eff_mhz": r_eff ** 2,
            "pearson_r_img_vs_gpu_active_cycles": r_cycles,
            "r2_img_vs_gpu_active_cycles": r_cycles ** 2,
            "pearson_r_img_vs_active_bin_med_mhz": r_bin_med,
            "r2_img_vs_active_bin_med_mhz": r_bin_med ** 2,
            "pearson_r_img_vs_active_bin_p90_mhz": r_bin_p90,
            "pearson_r_img_vs_temp_before": r_tbef,
            "pearson_r_img_vs_temp_after": r_taft,
            "ols_img_vs_eff_mhz": {"slope_img_s_per_mhz": slope_eff, "intercept": int_eff},
        },
    }


def analyze_micro():
    res = {}
    for name in ("micro_n400.json", "micro_n400_trace.json"):
        path = HERE / name
        if not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        by_mode = {}
        for mode in ("off", "whole"):
            ms = [s for s in d["samples"] if s["mode"] == mode]
            walls_ms = [s["wall_ns"] / 1e6 for s in ms]
            cycs = [s["counters"]["gpu_active_cycles"] for s in ms]
            core_cycs = [s["counters"]["core_active_cycles"] for s in ms]
            eff_walls = [s["effective_gpu_mhz_over_wall"] for s in ms]
            gpu_ms = [s["gpu_ns"][0] / 1e6 for s in ms if s["gpu_ns"]]
            eff_gpus = [s["effective_gpu_mhz_over_gpu_ns"] for s in ms if s["effective_gpu_mhz_over_gpu_ns"] is not None]
            by_mode[mode] = {
                "count": len(ms),
                "wall_ms": spread_stats(walls_ms),
                "gpu_active_cycles": spread_stats(cycs),
                "core_active_cycles": spread_stats(core_cycs),
                "eff_mhz_over_wall": spread_stats(eff_walls),
                "gpu_ms": spread_stats(gpu_ms) if gpu_ms else None,
                "eff_mhz_over_gpu_ns": spread_stats(eff_gpus) if eff_gpus else None,
            }
        res[name] = by_mode
    return res


def main():
    summary = {
        "calibration": json.loads((HERE / "calibration.json").read_text(encoding="utf-8")) if (HERE / "calibration.json").exists() else None,
        "vit_b64": analyze_vit(64),
        "vit_b16": analyze_vit(16),
        "micro": analyze_micro(),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
