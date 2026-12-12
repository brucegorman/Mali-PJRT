"""Analyze all Campaign C results: main sweep, correlations, before/after process-control variance, Study A, and Study B."""

import json

from abba_stats import update_intervals
from final_table import bg_stats, write_final_table, write_json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2]
ROOT = HERE.parents[3]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pearson_r(xs, ys):
    if len(xs) < 3:
        return None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return None
    return num / (denx * deny)


def cv_and_range(vals):
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    rng_pct = 100.0 * (max(vals) - min(vals)) / min(vals)
    return {
        "n": len(vals),
        "median": statistics.median(vals),
        "mean": m,
        "cv_pct": 100.0 * sd / m if m else 0.0,
        "range_over_min_pct": rng_pct,
        "min": min(vals),
        "max": max(vals),
    }


def main():
    for name, args in (
        ("study_a_results.json", ("mode", "off", "whole", "whole")),
        ("followup/issue2_sampler_abba_results.json", ("sampler_on", False, True, "on")),
    ):
        path = HERE / name
        experiment = load_json(path)
        for batch in experiment["batches"].values():
            update_intervals(batch, *args)
        write_json(path, experiment)
    write_final_table()

    out = {}

    if (HERE / "step0_cpu_affinity.json").exists():
        s0 = load_json(HERE / "step0_cpu_affinity.json")
        out["step0_affinity_selected"] = s0["selected_cpu_setting"]
        out["step0_summary"] = s0["summary"]

    if (HERE / "step0_sampler_overhead.json").exists():
        ov = load_json(HERE / "step0_sampler_overhead.json")
        out["step0_overhead"] = ov["summary"]

    if (HERE / "main_sweep_results.json").exists():
        ms = load_json(HERE / "main_sweep_results.json")
        out["controls"] = {
            "vals": [c["examples_per_s"] for c in ms["controls_cpu_fp32_b8"]],
            **cv_and_range([c["examples_per_s"] for c in ms["controls_cpu_fp32_b8"]]),
        }
        print("=== CONTROLS (Tiny ViT b8 cpu-fp32) ===")
        print(out["controls"])

        print("\n=== TINY VIT MAIN SWEEP (pin-2big CPU) ===")
        vit_table = []
        for row in ms["vit_summary"]:
            b = row["batch"]
            trials = ms["vit_trials"][str(b)]
            spreads = {}
            for c in ("cpu-fp32", "cpu-mixed", "mali-fp32", "mali-mixed"):
                sub = [t for t in trials if t["case"] == c]
                spreads[c] = cv_and_range([t["examples_per_s"] for t in sub])
            m = row["medians_img_per_s"]
            f = row["mali_eff_mhz_median"]
            print(
                f"b={b:3d} (steps={row['steps']:3d}): "
                f"cpu_fp32={m['cpu-fp32']:6.2f} (CV {spreads['cpu-fp32']['cv_pct']:.2f}%) | "
                f"cpu_mix={m['cpu-mixed']:6.2f} (CV {spreads['cpu-mixed']['cv_pct']:.2f}%) | "
                f"mali_fp32={m['mali-fp32']:6.2f} ({f['mali-fp32']:.0f} Mcycles/s, CV {spreads['mali-fp32']['cv_pct']:.2f}%) | "
                f"mali_mix={m['mali-mixed']:6.2f} ({f['mali-mixed']:.0f} Mcycles/s, CV {spreads['mali-mixed']['cv_pct']:.2f}%) | "
                f"best={row['best_over_best']:.3f}x ({row['best_mali']}/{row['best_cpu']})"
            )
            vit_table.append({**row, "spreads": spreads})
        out["vit_table"] = vit_table

        print("\n=== MLP B4096 96 STEPS ===")
        print(json.dumps(ms["mlp_summary"], indent=2))
        mlp_spreads = {}
        for c in ("cpu-fp32", "cpu-mixed", "mali-mixed-default", "mali-mixed-packed"):
            sub = [t for t in ms["mlp_trials"] if t["case_name"] == c]
            mlp_spreads[c] = cv_and_range([t["total_train_s"] for t in sub])
            print(f"  {c:20s}: median={mlp_spreads[c]['median']:.3f}s, CV={mlp_spreads[c]['cv_pct']:.2f}%, range={mlp_spreads[c]['range_over_min_pct']:.2f}%")
        out["mlp_spreads_s"] = mlp_spreads

        print("\n=== RESNET-8 B16 FP32 ===")
        print(json.dumps({k: v for k, v in ms["resnet_summary"].items() if k != "oob_native_compile_error"}, indent=2))
        rn_spreads = {}
        for c in ("cpu-native", "mali-im2col-pad4"):
            sub = [t for t in ms["resnet_trials"] if t["case"] == c]
            rn_spreads[c] = cv_and_range([t["examples_per_s"] for t in sub])
            print(f"  {c:20s}: median={rn_spreads[c]['median']:.2f} img/s, CV={rn_spreads[c]['cv_pct']:.2f}%, range={rn_spreads[c]['range_over_min_pct']:.2f}%")
        out["resnet_spreads"] = rn_spreads

        # OOB error log extract
        oob_log = (HERE / ms["resnet_summary"]["oob_native_compile_error"]["log_file"]).read_text(encoding="utf-8", errors="replace")
        err_lines = [l for l in oob_log.splitlines() if any(w in l.lower() for w in ("error:", "failed to legalize", "stablehlo", "illegal", "invalid_argument"))]
        print("\n=== RESNET OOB COMPILE ERROR LINES ===")
        for l in err_lines[:15]:
            print(" ", l)
        out["oob_error_lines"] = err_lines

        # 24-step numerical checks
        vit_ok = all(cand["checks"]["cpu_fp32"]["pass"] and cand["checks"]["cpu_same_precision"]["pass"] for b in ms["vit_numerical_24"].values() for cand in b.values())
        mlp_ok = all(cand["checks"]["cpu-fp32"]["pass"] and cand["checks"]["cpu-mixed"]["pass"] for cand in ms["mlp_numerical_24"].values())
        rn_ok = ms["resnet_numerical_24"]["mali-im2col-pad4"]["check_vs_cpu_native"]["pass"]
        print(f"\n=== 24-STEP NUMERICAL CHECKS: ViT={vit_ok}, MLP={mlp_ok}, ResNet={rn_ok} ===")
        out["numerical_checks"] = {"vit": vit_ok, "mlp": mlp_ok, "resnet": rn_ok}

        # Correlations across all timed runs (normalized within each (model, batch, case) group!)
        groups = {}
        all_timed = []
        for b, trials in ms["vit_trials"].items():
            for t in trials:
                all_timed.append(("vit", f"b{b}-{t['case']}", t["examples_per_s"], t))
        for t in ms["mlp_trials"]:
            all_timed.append(("mlp", t["case_name"], t["pairs_per_s"], t))
        for t in ms["resnet_trials"]:
            all_timed.append(("resnet", t["case"], t["examples_per_s"], t))
        residual_anoms = [
            (m, key, t["label"], rate, t["bg_during"]["bg_cpu_mean_pct"], t["bg_during"]["bg_cpu_max_pct_ge250ms"])
            for m, key, rate, t in all_timed
            if t["bg_during"]["bg_cpu_mean_pct"] > 5.0 or (t["bg_during"]["bg_cpu_max_pct_ge250ms"] or 0) > 15.0
        ]
        out["residual_anomalies_in_final"] = residual_anoms
        print("\n=== RESIDUAL ANOMALIES STILL IN FINAL (attempt=2 also triggered) ===")
        for x in residual_anoms:
            print(" ", x)
        print("\n=== CPU & MALI HIGH-VAR PER-REPEAT DIAGNOSTIC (CV > 4%) ===")
        for b in ("8", "16", "32", "64", "128"):
            for c in ("cpu-fp32", "cpu-mixed", "mali-fp32", "mali-mixed"):
                sub = [t for t in ms["vit_trials"][b] if t["case"] == c]
                vals = [round(t["examples_per_s"], 2) for t in sub]
                bgs = [f"{t['bg_during']['bg_cpu_mean_pct']:.1f}/{t['bg_during']['bg_cpu_max_pct_ge250ms']:.1f}" for t in sub]
                ts = [f"{t['thermal_before']['celsius']['CPU']:.1f}->{t['thermal_after']['celsius']['CPU']:.1f}" for t in sub]
                if statistics.stdev(vals) / statistics.mean(vals) > 0.04:
                    print(f"  HIGH_VAR b{b} {c}: img/s={vals}, bg={bgs}, CPU_T={ts}")
        for m, key, rate, t in all_timed:
            groups.setdefault((m, key), []).append((rate, t))

        rel_rates, bgs_mean, bgs_max, temps_after, temps_before = [], [], [], [], []
        mali_rel_rates, mali_rel_freqs, mali_bgs_mean = [], [], []
        for (m, key), items in groups.items():
            med_rate = statistics.median(r for r, _ in items)
            mali_freqs = [t.get("effective_gpu_mhz_over_train_s") for _, t in items if t.get("effective_gpu_mhz_over_train_s")]
            med_freq = statistics.median(mali_freqs) if mali_freqs else None
            for rate, t in items:
                rel_r = (rate / med_rate - 1.0) * 100.0
                rel_rates.append(rel_r)
                bgs_mean.append(t["bg_during"]["bg_cpu_mean_pct"])
                bgs_max.append(t["bg_during"]["bg_cpu_max_pct_ge250ms"])
                temps_after.append(t["thermal_after"]["celsius"]["GPU"])
                temps_before.append(t["thermal_before"]["celsius"]["GPU"])
                if med_freq and t.get("effective_gpu_mhz_over_train_s"):
                    mali_rel_rates.append(rel_r)
                    mali_rel_freqs.append((t["effective_gpu_mhz_over_train_s"] / med_freq - 1.0) * 100.0)
                    mali_bgs_mean.append(t["bg_during"]["bg_cpu_mean_pct"])

        corrs = {
            "within_config_rel_rate_vs_bg_mean_r": pearson_r(rel_rates, bgs_mean),
            "within_config_rel_rate_vs_bg_max_r": pearson_r(rel_rates, bgs_max),
            "within_config_rel_rate_vs_gpu_temp_before_r": pearson_r(rel_rates, temps_before),
            "within_config_rel_rate_vs_gpu_temp_after_r": pearson_r(rel_rates, temps_after),
            "within_config_mali_rel_throughput_vs_rel_active_cycle_rate_r": pearson_r(mali_rel_rates, mali_rel_freqs),
            "within_config_mali_rel_rate_vs_bg_mean_r": pearson_r(mali_rel_rates, mali_bgs_mean),
            "n_timed_runs": len(rel_rates),
            "n_mali_runs": len(mali_rel_rates),
        }
        # Describe paired first-attempt and retry rates; some retries are still flagged.
        if (HERE / "flagged_anomalies.json").exists():
            anoms = load_json(HERE / "flagged_anomalies.json")
            out["flagged_anomalies_count"] = len(anoms)
            pairs_anom = []
            flat_by_label = {t["label"]: t for _, _, _, t in all_timed}
            for a in anoms:
                lbl = a["label"]
                if lbl in flat_by_label:
                    rerun = flat_by_label[lbl]
                    orig = a["original_row"]
                    r_orig = orig.get("examples_per_s") or orig.get("pairs_per_s")
                    r_rerun = rerun.get("examples_per_s") or rerun.get("pairs_per_s")
                    pairs_anom.append({
                        "label": lbl,
                        "orig_rate": r_orig,
                        "rerun_rate": r_rerun,
                        "rerun_over_orig_pct": (r_rerun / r_orig - 1.0) * 100.0,
                        "orig_bg_mean": bg_stats(orig)[0],
                        "orig_bg_max": bg_stats(orig)[1],
                        "rerun_bg_mean": bg_stats(rerun)[0],
                        "rerun_bg_max": bg_stats(rerun)[1],
                    })
            corrs["anomaly_vs_rerun"] = pairs_anom
            if len(pairs_anom) >= 3:
                corrs["anomaly_speedup_vs_bg_max_drop_r"] = pearson_r(
                    [p["rerun_over_orig_pct"] for p in pairs_anom],
                    [p["orig_bg_max"] - p["rerun_bg_max"] for p in pairs_anom],
                )
        out["correlations"] = corrs
        print("\n=== CORRELATIONS ===")
        print(json.dumps(corrs, indent=2))

        # Before vs After Process Control variance comparison against historical campaigns
        hist_vit = load_json(HERE.parent / "vit-sweep/sweep-results.json")["timed"]
        hist_rebench = load_json(BENCH / "data/valhall-y36m/rebench-results.json")["trials"]
        hist_pad4 = load_json(HERE.parent / "resnet-investigation/pad4/pad4-results.json")["timed"]
        hist_b128 = load_json(HERE.parent / "vit-sweep/memory/batch128.json")["timed"]
        hist_freq_b64 = load_json(HERE.parent / "vit-sweep/frequency/vit_b64.json")["trials"]
        hist_freq_b16 = load_json(HERE.parent / "vit-sweep/frequency/vit_b16.json")["trials"]

        var_cmp = []
        for b in (2, 4, 8, 16, 32, 64):
            for c in ("cpu-fp32", "cpu-mixed", "mali-fp32", "mali-mixed"):
                old_v = [r["examples_per_s"] for r in hist_vit[str(b)] if f"{r['platform']}-{r['precision']}" == c]
                new_v = [r["examples_per_s"] for r in ms["vit_trials"][str(b)] if r["case"] == c]
                var_cmp.append({
                    "workload": f"vit-b{b}-{c}",
                    "old_cv_pct": cv_and_range(old_v)["cv_pct"],
                    "new_cv_pct": cv_and_range(new_v)["cv_pct"],
                    "old_range_pct": cv_and_range(old_v)["range_over_min_pct"],
                    "new_range_pct": cv_and_range(new_v)["range_over_min_pct"],
                })
        # Also b128, freq b64/b16, MLP, ResNet-8 pad4
        for c in ("cpu-mixed", "mali-fp32", "mali-mixed"):
            old_v = [r["examples_per_s"] for r in hist_b128 if r["case"] == c]
            new_v = [r["examples_per_s"] for r in ms["vit_trials"]["128"] if r["case"] == c]
            var_cmp.append({
                "workload": f"vit-b128-{c}",
                "old_cv_pct": cv_and_range(old_v)["cv_pct"],
                "new_cv_pct": cv_and_range(new_v)["cv_pct"],
                "old_range_pct": cv_and_range(old_v)["range_over_min_pct"],
                "new_range_pct": cv_and_range(new_v)["range_over_min_pct"],
            })
        for old_c, new_c in (("fp32-cpu", "cpu-fp32"), ("mixed-cpu", "cpu-mixed"), ("packed-mali", "mali-mixed-packed")):
            old_v = [r["total_train_s"] for r in hist_rebench if r["case"] == old_c]
            new_v = [r["total_train_s"] for r in ms["mlp_trials"] if r["case_name"] == new_c]
            var_cmp.append({
                "workload": f"mlp-{new_c}",
                "old_cv_pct": cv_and_range(old_v)["cv_pct"],
                "new_cv_pct": cv_and_range(new_v)["cv_pct"],
                "old_range_pct": cv_and_range(old_v)["range_over_min_pct"],
                "new_range_pct": cv_and_range(new_v)["range_over_min_pct"],
            })
        rn16 = next(x for x in hist_pad4 if x["batch"] == 16)["trials"]
        for c in ("cpu-native", "mali-im2col-pad4"):
            old_v = [r["examples_per_s"] for r in rn16 if r["case"] == c]
            new_v = [r["examples_per_s"] for r in ms["resnet_trials"] if r["case"] == c]
            var_cmp.append({
                "workload": f"resnet-b16-{c}",
                "old_cv_pct": cv_and_range(old_v)["cv_pct"],
                "new_cv_pct": cv_and_range(new_v)["cv_pct"],
                "old_range_pct": cv_and_range(old_v)["range_over_min_pct"],
                "new_range_pct": cv_and_range(new_v)["range_over_min_pct"],
            })

        # Note vit_freq (6 repeats without process control) vs campaign-c vit b64/b16 mali-mixed
        var_cmp.append({
            "workload": "vit-b64-mali-mixed (vs frequency/ n=6)",
            "old_cv_pct": cv_and_range([r["examples_per_s"] for r in hist_freq_b64])["cv_pct"],
            "new_cv_pct": cv_and_range([r["examples_per_s"] for r in ms["vit_trials"]["64"] if r["case"] == "mali-mixed"])["cv_pct"],
            "old_range_pct": cv_and_range([r["examples_per_s"] for r in hist_freq_b64])["range_over_min_pct"],
            "new_range_pct": cv_and_range([r["examples_per_s"] for r in ms["vit_trials"]["64"] if r["case"] == "mali-mixed"])["range_over_min_pct"],
        })
        out["variance_comparison"] = var_cmp
        improved = sum(1 for row in var_cmp if row["new_cv_pct"] < row["old_cv_pct"])
        mali_rows = [row for row in var_cmp if "mali" in row["workload"] and "vs frequency" not in row["workload"]]
        cpu_rows = [row for row in var_cmp if "cpu" in row["workload"]]
        mali_improved = sum(1 for row in mali_rows if row["new_cv_pct"] < row["old_cv_pct"])
        cpu_improved = sum(1 for row in cpu_rows if row["new_cv_pct"] < row["old_cv_pct"])
        print(f"\n=== VARIANCE BEFORE vs AFTER PROCESS CONTROL ({improved}/{len(var_cmp)} reduced CV; Mali {mali_improved}/{len(mali_rows)}, CPU {cpu_improved}/{len(cpu_rows)}) ===")
        for row in var_cmp:
            print(f"  {row['workload']:38s}: CV {row['old_cv_pct']:5.2f}% -> {row['new_cv_pct']:5.2f}% | range {row['old_range_pct']:5.2f}% -> {row['new_range_pct']:5.2f}%")

        # Also extract max numerical check errors across 24-step checks
        vit_max_loss = max(cand["checks"][ref]["max_abs_loss_error"] for b in ms["vit_numerical_24"].values() for cand in b.values() for ref in ("cpu_fp32", "cpu_same_precision"))
        vit_max_l2 = max(cand["checks"][ref]["relative_l2_checkpoint_error"] for b in ms["vit_numerical_24"].values() for cand in b.values() for ref in ("cpu_fp32", "cpu_same_precision"))
        mlp_max_l2 = max(cand["checks"][ref]["relative_l2_checkpoint_error"] for cand in ms["mlp_numerical_24"].values() for ref in ("cpu-fp32", "cpu-mixed"))
        rn_chk = ms["resnet_numerical_24"]["mali-im2col-pad4"]["check_vs_cpu_native"]
        out["numerical_max_errors"] = {
            "vit_max_abs_loss": vit_max_loss,
            "vit_max_rel_l2": vit_max_l2,
            "mlp_max_rel_l2": mlp_max_l2,
            "resnet_max_abs_loss": rn_chk["max_abs_loss_error"],
            "resnet_rel_l2": rn_chk["relative_l2_checkpoint_error"],
        }
        print("\n=== NUMERICAL MAX ERRORS ===", out["numerical_max_errors"])

    if (HERE / "study_a_results.json").exists():
        sa = load_json(HERE / "study_a_results.json")
        out["study_a"] = {
            "round8_reference": sa["round8_reference"],
            "batches": {
                b: {k: v for k, v in info.items() if k != "trials"}
                for b, info in sa["batches"].items()
            },
        }
        print("\n=== STUDY A SUMMARY ===")
        print(json.dumps(out["study_a"], indent=2))

    if (HERE / "study_b_part1_results.json").exists():
        out["study_b_part1"] = load_json(HERE / "study_b_part1_results.json")
    if (HERE / "study_b_part2_results.json").exists():
        sb2 = load_json(HERE / "study_b_part2_results.json")
        out["study_b_part2_summary"] = sb2["summary"]
        print("\n=== STUDY B PART 2 SUMMARY ===")
        print(json.dumps(sb2["summary"], indent=2))
    if (HERE / "flagged_anomalies.json").exists():
        anoms = load_json(HERE / "flagged_anomalies.json")
        out["all_flagged_anomalies"] = [
            {k: v for k, v in a.items() if k != "original_row"}
            for a in anoms
        ]
        print(f"\n=== TOTAL FLAGGED ANOMALIES ACROSS CAMPAIGN: {len(anoms)} ===")
        for a in out["all_flagged_anomalies"]:
            print(" ", a)

    (HERE / "analysis_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
