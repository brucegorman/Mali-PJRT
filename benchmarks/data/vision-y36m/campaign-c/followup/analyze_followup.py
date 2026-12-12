"""Analyze Campaign C follow-up experiments (Issue 1 CPU baselines & Issue 2 paired ABBA sampler effect)."""

import json
from pathlib import Path
from statistics import mean, median, stdev
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent

sys.path.insert(0, str(CAMPAIGN))
from abba_stats import paired_median_intervals
from final_table import bg_stats, write_json


def cv_pct(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return 100.0 * stdev(vals) / m if m else 0.0


def load_raw_anomalies(raw_dir):
    anomalies = []
    for p in sorted(raw_dir.glob("*-anomaly1.json")):
        orig = json.loads(p.read_text(encoding="utf-8"))
        lbl = p.name.removesuffix("-anomaly1.json")
        rerun_path = raw_dir / f"{lbl}.json"
        rerun = json.loads(rerun_path.read_text(encoding="utf-8")) if rerun_path.exists() else None
        metric_key = "examples_per_s" if "examples_per_s" in orig else "pairs_per_s"
        anomalies.append({
            "label": lbl,
            "file": p.name,
            "orig_metric": orig[metric_key],
            "orig_bg_mean_pct": orig["bg_during"]["bg_cpu_mean_pct"],
            "orig_bg_max_pct": orig["bg_during"]["bg_cpu_max_pct_ge250ms"],
            "rerun_metric": rerun[metric_key] if rerun else None,
            "rerun_bg_mean_pct": rerun["bg_during"]["bg_cpu_mean_pct"] if rerun else None,
            "rerun_bg_max_pct": rerun["bg_during"]["bg_cpu_max_pct_ge250ms"] if rerun else None,
            "rerun_also_flagged": (
                rerun is not None and (
                    bg_stats(rerun)[0] > 5.0 or bg_stats(rerun)[1] > 15.0
                )
            ),
        })
    return anomalies


def paired_abba_stats(trials, *, n_boot=10000, seed=47):
    """Paired ABBA quartet analysis.

    Each quad p contains 2 sampler_off runs (i1, i4) and 2 sampler_on runs (i2, i3).
    Bootstrap resamples the K=5 ABBA quads (with replacement) rather than treating
    OFF and ON runs as independent samples.
    """
    pairs = sorted({t["pair"] for t in trials})
    quads = []
    for p in pairs:
        offs = [t for t in trials if t["pair"] == p and not t["sampler_on"]]
        ons = [t for t in trials if t["pair"] == p and t["sampler_on"]]
        assert len(offs) == 2 and len(ons) == 2, f"Incomplete pair {p}"
        off_vals = [x["examples_per_s"] for x in offs]
        on_vals = [x["examples_per_s"] for x in ons]
        off_m = float(np.mean(off_vals))
        on_m = float(np.mean(on_vals))
        on_mhz = [x["effective_gpu_mhz_over_train_s"] for x in ons]
        quads.append({
            "pair": p,
            "off_vals": off_vals,
            "on_vals": on_vals,
            "off_mean": off_m,
            "on_mean": on_m,
            "diff_on_minus_off": on_m - off_m,
            "ratio_on_over_off": on_m / off_m,
            "pct_change_on_vs_off": 100.0 * (on_m / off_m - 1.0),
            "on_faster": on_m > off_m,
            "on_active_cycle_rate_mcycles_per_s": on_mhz,
            "on_active_cycle_rate_mcycles_per_s_mean": float(np.mean(on_mhz)),
            "tags_off": [x["tag"] for x in offs],
            "tags_on": [x["tag"] for x in ons],
        })

    off_all = np.array([v for q in quads for v in q["off_vals"]], dtype=np.float64)
    on_all = np.array([v for q in quads for v in q["on_vals"]], dtype=np.float64)
    quad_diffs = np.array([q["diff_on_minus_off"] for q in quads], dtype=np.float64)
    quad_ratios = np.array([q["ratio_on_over_off"] for q in quads], dtype=np.float64)
    k = len(quads)
    ci = paired_median_intervals(trials, "sampler_on", False, True)
    idx = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    boot_quad_diff_med = np.median(quad_diffs[idx], axis=1)
    boot_quad_ratio_gmean = np.exp(np.mean(np.log(quad_ratios[idx]), axis=1))
    boot_quad_ratio_med = np.median(quad_ratios[idx], axis=1)

    # Sign-flip reference assumes exchangeable signs; ABBA order was fixed.
    obs_mean_diff = float(np.mean(quad_diffs))
    exact_flips = []
    for mask in range(1 << k):
        signed = [quad_diffs[i] if (mask & (1 << i)) else -quad_diffs[i] for i in range(k)]
        exact_flips.append(float(np.mean(signed)))
    p_two_sided = sum(1 for x in exact_flips if abs(x) >= abs(obs_mean_diff) - 1e-12) / len(exact_flips)
    p_one_sided_on_gt_off = sum(1 for x in exact_flips if x >= obs_mean_diff - 1e-12) / len(exact_flips)

    on_mhz_all = [t["effective_gpu_mhz_over_train_s"] for t in trials if t["sampler_on"]]
    off_active_cycle_rate_note = "N/A (sampler OFF)"

    return {
        "n_quads": k,
        "pooled_ci_method": ci["ci_method"],
        "n_off": int(len(off_all)),
        "n_on": int(len(on_all)),
        "on_faster_quads": sum(1 for q in quads if q["on_faster"]),
        "quads": quads,
        "off_median": float(np.median(off_all)),
        "off_paired_quad_boot_ci95": ci["control_ci95"],
        "off_min_max": [float(np.min(off_all)), float(np.max(off_all))],
        "off_cv_pct": cv_pct(off_all.tolist()),
        "on_median": float(np.median(on_all)),
        "on_paired_quad_boot_ci95": ci["treatment_ci95"],
        "on_min_max": [float(np.min(on_all)), float(np.max(on_all))],
        "on_cv_pct": cv_pct(on_all.tolist()),
        "on_active_cycle_rate_mcycles_per_s_median": float(median(on_mhz_all)),
        "on_active_cycle_rate_mcycles_per_s_min_max": [float(min(on_mhz_all)), float(max(on_mhz_all))],
        # Paired quad-resampled summaries
        "pooled_median_diff_on_minus_off": float(np.median(on_all) - np.median(off_all)),
        "paired_boot_pooled_median_diff_ci95": ci["diff_ci95"],
        "pooled_median_ratio_on_over_off": float(np.median(on_all) / np.median(off_all)),
        "paired_boot_pooled_median_ratio_ci95": ci["ratio_ci95"],
        "quad_diff_mean": obs_mean_diff,
        "paired_boot_quad_diff_mean_ci95": ci["paired_quartet_mean_diff_ci95"],
        "quad_diff_median": float(np.median(quad_diffs)),
        "paired_boot_quad_diff_median_ci95": [float(np.percentile(boot_quad_diff_med, 2.5)), float(np.percentile(boot_quad_diff_med, 97.5))],
        "quad_ratio_gmean": float(np.exp(np.mean(np.log(quad_ratios)))),
        "paired_boot_quad_ratio_gmean_ci95": [float(np.percentile(boot_quad_ratio_gmean, 2.5)), float(np.percentile(boot_quad_ratio_gmean, 97.5))],
        "quad_ratio_median": float(np.median(quad_ratios)),
        "paired_boot_quad_ratio_median_ci95": [float(np.percentile(boot_quad_ratio_med, 2.5)), float(np.percentile(boot_quad_ratio_med, 97.5))],
        "exact_perm_p_two_sided": p_two_sided,
        "exact_perm_p_one_sided_on_gt_off": p_one_sided_on_gt_off,
        "off_active_cycle_rate_note": off_active_cycle_rate_note,
    }


def main():
    issue1 = json.loads((HERE / "issue1_cpu_results.json").read_text(encoding="utf-8"))
    issue2 = json.loads((HERE / "issue2_sampler_abba_results.json").read_text(encoding="utf-8"))
    main_ms = json.loads((CAMPAIGN / "main_sweep_results.json").read_text(encoding="utf-8"))
    raw_dir = HERE / "raw"

    # --- Issue 1 full stats ---
    i1_trials = issue1["trials"]

    def summarize_issue1_group(filter_fn, metric_key):
        vals = [x[metric_key] for x in i1_trials if filter_fn(x)]
        bgs = [x["bg_during"]["bg_cpu_mean_pct"] for x in i1_trials if filter_fn(x)]
        return {
            "values": vals,
            "median": float(median(vals)),
            "min_max": [float(min(vals)), float(max(vals))],
            "cv_pct": cv_pct(vals),
            "bg_mean_pct_range": [float(min(bgs)), float(max(bgs))],
        }

    mlp_detail = {}
    for prec in ("fp32", "mixed"):
        for mode in issue1["cpu_modes"]:
            k = f"{prec}-{mode}"
            mlp_detail[k] = {
                "train_s": summarize_issue1_group(lambda x, p=prec, m=mode: x.get("group") == "mlp-cpu" and x["precision"] == p and x["cpu_mode"] == m, "total_train_s"),
                "pairs_per_s": summarize_issue1_group(lambda x, p=prec, m=mode: x.get("group") == "mlp-cpu" and x["precision"] == p and x["cpu_mode"] == m, "pairs_per_s"),
            }
    mlp_mali_ref_s = summarize_issue1_group(lambda x: x.get("group") == "ref-mlp-packed", "total_train_s")
    mlp_mali_ref_pps = summarize_issue1_group(lambda x: x.get("group") == "ref-mlp-packed", "pairs_per_s")

    resnet_detail = {}
    for mode in issue1["cpu_modes"]:
        resnet_detail[f"fp32-{mode}"] = summarize_issue1_group(
            lambda x, m=mode: x.get("group") == "resnet-cpu" and x["cpu_mode"] == m, "examples_per_s"
        )
    resnet_mali_ref = summarize_issue1_group(lambda x: x.get("group") == "ref-resnet-pad4", "examples_per_s")

    vit_detail = {}
    for b in (64, 128):
        vit_detail[str(b)] = {}
        for prec in ("fp32", "mixed"):
            for mode in issue1["cpu_modes"]:
                vit_detail[str(b)][f"{prec}-{mode}"] = summarize_issue1_group(
                    lambda x, bb=b, p=prec, m=mode: x.get("group") == f"vit-b{bb}-cpu" and x["precision"] == p and x["cpu_mode"] == m,
                    "examples_per_s",
                )
    vit_b64_mali_ref = summarize_issue1_group(lambda x: x.get("group") == "ref-vit-b64-mixed", "examples_per_s")

    # Main sweep values for old vs new comparisons
    main_mlp = main_ms["mlp_summary"]["medians_train_s"]
    main_resnet = main_ms["resnet_summary"]["medians_img_per_s"]
    main_vit = {r["batch"]: r for r in main_ms["vit_summary"]}

    # New vs Old Mali/CPU ratios
    # Cross-round ratios retain their source labels; a Mali reference does not establish CPU stability.
    best_mlp_key = min(mlp_detail, key=lambda k: mlp_detail[k]["train_s"]["median"])
    best_mlp_s = mlp_detail[best_mlp_key]["train_s"]["median"]
    best_rn_key = max(resnet_detail, key=lambda k: resnet_detail[k]["median"])
    best_rn_ips = resnet_detail[best_rn_key]["median"]

    best_vit_b64_key = max(vit_detail["64"], key=lambda k: vit_detail["64"][k]["median"])
    best_vit_b64_ips = vit_detail["64"][best_vit_b64_key]["median"]
    best_vit_b128_key = max(vit_detail["128"], key=lambda k: vit_detail["128"][k]["median"])
    best_vit_b128_ips = vit_detail["128"][best_vit_b128_key]["median"]

    # --- Issue 2 paired ABBA stats ---
    issue2_paired = {}
    for b_str in ("2", "16", "64"):
        issue2_paired[b_str] = paired_abba_stats(issue2["batches"][b_str]["trials"])

    # --- Pre-disconnect vs Post-reconnect check for b16 ---
    b16_trials = issue2["batches"]["16"]["trials"]
    # p4i2 through p5i4 were run after reconnect (verified by file mtimes)
    b16_split = {}
    pre_tags = {"p1i1", "p1i2", "p1i3", "p1i4", "p2i1", "p2i2", "p2i3", "p2i4", "p3i1", "p3i2", "p3i3", "p3i4", "p4i1"}
    for t in b16_trials:
        t["phase"] = "pre_disconnect" if t["tag"] in pre_tags else "post_reconnect"

    for phase in ("pre_disconnect", "post_reconnect"):
        b16_split[phase] = {}
        for s_on in (False, True):
            sub = [t for t in b16_trials if t["phase"] == phase and t["sampler_on"] == s_on]
            vals = [t["examples_per_s"] for t in sub]
            b16_split[phase]["sampler_on" if s_on else "sampler_off"] = {
                "n": len(vals),
                "labels": [t["label"] for t in sub],
                "values": vals,
                "median": float(median(vals)),
                "mean": float(mean(vals)),
                "min_max": [float(min(vals)), float(max(vals))],
                "active_cycle_rate_mcycles_per_s": [t["effective_gpu_mhz_over_train_s"] for t in sub] if s_on else None,
            }

    anomalies = load_raw_anomalies(raw_dir)
    out = {
        "issue1_detail": {
            "mlp": mlp_detail,
            "mlp_best_cpu": best_mlp_key,
            "mlp_mali_packed_ref_train_s": mlp_mali_ref_s,
            "mlp_mali_packed_ref_pairs_per_s": mlp_mali_ref_pps,
            "resnet": resnet_detail,
            "resnet_best_cpu": best_rn_key,
            "resnet_mali_pad4_ref": resnet_mali_ref,
            "vit": vit_detail,
            "vit_best_cpu": {"64": best_vit_b64_key, "128": best_vit_b128_key},
            "vit_b64_mali_ref": vit_b64_mali_ref,
            "ratios_comparison": {
                "mlp_packed": {
                    "old_cpu_config": "fp32-pin-2big (main_sweep)",
                    "old_cpu_s": main_mlp["cpu-fp32"],
                    "old_mali_s": main_mlp["mali-mixed-packed"],
                    "old_ratio": main_mlp["cpu-fp32"] / main_mlp["mali-mixed-packed"],
                    "new_cpu_config": f"{best_mlp_key} (issue1)",
                    "new_cpu_s": best_mlp_s,
                    "new_mali_ref_s": mlp_mali_ref_s["median"],
                    "new_ratio_within_issue1": best_mlp_s / mlp_mali_ref_s["median"],
                    "new_ratio_vs_main_mali": best_mlp_s / main_mlp["mali-mixed-packed"],
                },
                "mlp_oob_default": {
                    "old_ratio": main_mlp["cpu-fp32"] / main_mlp["mali-mixed-default"],
                    "new_ratio_vs_best_cpu": best_mlp_s / main_mlp["mali-mixed-default"],
                },
                "resnet_pad4": {
                    "old_cpu_config": "fp32-pin-2big (main_sweep)",
                    "old_cpu_ips": main_resnet["cpu-native"],
                    "old_mali_ips": main_resnet["mali-im2col-pad4"],
                    "old_ratio": main_resnet["mali-im2col-pad4"] / main_resnet["cpu-native"],
                    "new_cpu_config": f"{best_rn_key} (issue1)",
                    "new_cpu_ips": best_rn_ips,
                    "new_mali_ref_ips": resnet_mali_ref["median"],
                    "new_ratio_within_issue1": resnet_mali_ref["median"] / best_rn_ips,
                    "new_ratio_vs_main_mali": main_resnet["mali-im2col-pad4"] / best_rn_ips,
                },
                "vit_b64": {
                    "main_cpu_config": "mixed-pin-2big (main_sweep)",
                    "main_cpu_ips": main_vit[64]["medians_img_per_s"]["cpu-mixed"],
                    "main_mali_ips": main_vit[64]["medians_img_per_s"]["mali-mixed"],
                    "old_ratio_main": main_vit[64]["medians_img_per_s"]["mali-mixed"] / main_vit[64]["medians_img_per_s"]["cpu-mixed"],
                    "issue1_best_cpu_config": f"{best_vit_b64_key} (issue1)",
                    "issue1_cpu_ips": best_vit_b64_ips,
                    "issue1_mali_ref_ips": vit_b64_mali_ref["median"],
                    "issue1_ratio_within": vit_b64_mali_ref["median"] / best_vit_b64_ips,
                    "issue2_off_mali_ips": issue2_paired["64"]["off_median"],
                    "ratio_issue2_off_vs_main_cpu": issue2_paired["64"]["off_median"] / main_vit[64]["medians_img_per_s"]["cpu-mixed"],
                    "ratio_issue2_off_vs_issue1_cpu": issue2_paired["64"]["off_median"] / best_vit_b64_ips,
                },
                "vit_b128": {
                    "main_cpu_config": "mixed-pin-2big (main_sweep)",
                    "main_cpu_ips": main_vit[128]["medians_img_per_s"]["cpu-mixed"],
                    "main_mali_ips": main_vit[128]["medians_img_per_s"]["mali-mixed"],
                    "old_ratio_main": main_vit[128]["medians_img_per_s"]["mali-mixed"] / main_vit[128]["medians_img_per_s"]["cpu-mixed"],
                    "issue1_best_cpu_config": f"{best_vit_b128_key} (issue1)",
                    "issue1_cpu_ips": best_vit_b128_ips,
                    "issue1_cpu_pin2big_ips": vit_detail["128"]["mixed-pin-2big"]["median"],
                    "ratio_main_mali_vs_issue1_best_cpu": main_vit[128]["medians_img_per_s"]["mali-mixed"] / best_vit_b128_ips,
                },
            },
        },
        "issue2_paired_abba": issue2_paired,
        "issue2_b16_disconnect_split": b16_split,
        "anomalies": {
            "total": len(anomalies),
            "issue1_count": sum(1 for a in anomalies if a["label"].startswith("issue1-")),
            "issue2_b2_count": sum(1 for a in anomalies if a["label"].startswith("issue2-vit-b2-")),
            "issue2_b16_count": sum(1 for a in anomalies if a["label"].startswith("issue2-vit-b16-")),
            "issue2_b64_count": sum(1 for a in anomalies if a["label"].startswith("issue2-vit-b64-")),
            "items": anomalies,
        },
    }
    write_json(HERE / "followup_summary.json", out)
    print(json.dumps({
        "ratios": out["issue1_detail"]["ratios_comparison"],
        "issue2": {
            b: {
                "off_median": v["off_median"],
                "off_ci95": v["off_paired_quad_boot_ci95"],
                "off_min_max": v["off_min_max"],
                "on_median": v["on_median"],
                "on_ci95": v["on_paired_quad_boot_ci95"],
                "on_min_max": v["on_min_max"],
                "on_faster_quads": f"{v['on_faster_quads']}/{v['n_quads']}",
                "pooled_med_diff": v["pooled_median_diff_on_minus_off"],
                "paired_boot_med_diff_ci95": v["paired_boot_pooled_median_diff_ci95"],
                "pooled_med_ratio": v["pooled_median_ratio_on_over_off"],
                "paired_boot_med_ratio_ci95": v["paired_boot_pooled_median_ratio_ci95"],
                "quad_diff_mean": v["quad_diff_mean"],
                "paired_boot_quad_diff_mean_ci95": v["paired_boot_quad_diff_mean_ci95"],
                "quad_ratio_gmean": v["quad_ratio_gmean"],
                "paired_boot_quad_ratio_gmean_ci95": v["paired_boot_quad_ratio_gmean_ci95"],
                "exact_perm_p_two_sided": v["exact_perm_p_two_sided"],
                "on_active_cycle_rate_mcycles_per_s_median": v["on_active_cycle_rate_mcycles_per_s_median"],
            }
            for b, v in issue2_paired.items()
        },
        "b16_split": b16_split,
        "anomalies_counts": {k: v for k, v in out["anomalies"].items() if k != "items"},
    }, indent=2))


if __name__ == "__main__":
    main()
