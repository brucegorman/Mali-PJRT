"""Recompute the publication tables from the Tiny ViT measurement archive."""

import json
from pathlib import Path
import re
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
MIB = 2**20
MATMUL_FLOP_PER_IMAGE = 6 * (64 * 48 * 64 + 3 * (64 * (64 * 192 + 64 * 64 + 64 * 128 + 128 * 64)
                                              + 2 * 4 * 64 * 64 * 16) + 64 * 10) - 2 * 64 * 48 * 64


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def memory_fit(batches, values):
    fixed, slope = np.linalg.lstsq(np.column_stack((np.ones(len(batches)), batches)), values, rcond=None)[0]
    residual = np.asarray(values) - (fixed + slope * np.asarray(batches))
    r2 = 1 - float(residual @ residual) / float(np.sum((values - np.mean(values))**2))
    return float(fixed), float(slope), r2


def render():
    data = read("sweep-results.json")
    capacity = read("capacity.json")
    batches = data["manifest"]["batches"]
    summary = sorted(data["summary"], key=lambda row: row["batch"])
    cases = ("cpu-fp32", "cpu-mixed", "mali-fp32", "mali-mixed")
    text = ["# Tiny ViT batch sweep on the vivo Y36m\n\n"]
    text.append("All compilation and training ran on the phone with the pinned IREE compiler and the CIFAR-10 fixture. "
                "Every timed trial discarded one warm-up and synchronized after each update. Training time excludes compilation and validation. "
                "Trials rotated device/precision order within each batch, with at least 20 s of cooling, thermal status 0, and a CPU/GPU start cap of 38 °C. "
                "The device allocator statistic is the worker's IREE counter at exit. The pinned Vulkan release path omits a statistics decrement, "
                "so reported peaks can grow with the number of updates. [Allocator source audit](ALLOCATOR.md) "
                "[Raw trials and sample fingerprints](sweep-results.json) · [Reproduction commands](REPRODUCE.md)\n\n")
    text.append("## Capacity probe\n\n| Batch | Precision | Outcome | Allocator peak (MiB) | Compile/load (s) |\n|---:|---|---|---:|---:|\n")
    for row in capacity:
        if "train_s" in row:
            text.append(f"| {row['batch']} | {row['precision']} | 24 updates completed | {row['iree_allocator']['device_bytes_peak']/MIB:.2f} | "
                        f"{row['training_compile']['compile_and_load_s']:.2f} |\n")
        else:
            text.append(f"| {row['batch']} | {row['case']} | failed | — | — |\n")
    text.append("\n[Capacity records, allocator output and Android MemAvailable](capacity.json)\n\n")
    text.append("## Formal throughput\n\n| Batch | Steps | CPU FP32 | CPU mixed | Mali FP32 | Mali mixed | Best CPU | Best Mali | Mali / CPU |\n"
                "|---:|---:|---:|---:|---:|---:|---|---|---:|\n")
    for row in summary:
        r = row["medians_images_per_s"]
        quality = data["numerical_24_steps"][str(row["batch"])]
        cells = [f"{r[k]:.2f}" + (" †" if not all(c["pass"] for c in quality[k]["checks"].values()) else "") for k in cases]
        ratio = f"{row['mali_over_cpu']:.3f}×" if row["mali_over_cpu"] is not None else "—"
        text.append(f"| {row['batch']} | {row['steps']} | " + " | ".join(cells) +
                    f" | {row['best']['cpu'] or '—'} | {row['best']['mali'] or '—'} | {ratio} |\n")
    text.append("\nImages/s, median of three trials. † marks a configuration outside the original 24-step loss or checkpoint tolerance. "
                "Each ratio uses only eligible configurations.\n\n")
    trials = [r for rows in data["timed"].values() for r in rows]
    if trials:
        times = [r["train_s"] for r in trials]
        assert min(times) >= data["manifest"]["min_window_s"]
        start = [r["thermal_before"]["celsius"][c] for r in trials for c in ("CPU", "GPU")]
        assert max(start) <= data["manifest"]["start_celsius_cap"]
        assert all(r["thermal_before"]["status"] == 0 for r in trials)
        controls = [r["examples_per_s"] for r in data["controls"]]
        power = [line.strip() for line in data["manifest"]["battery_before"] if "USB powered" in line]
        if data["manifest"].get("battery_after"):
            power.extend(line.strip() for line in data["manifest"]["battery_after"] if "USB powered" in line)
        text.append(f"The {len(trials)} accepted timing windows ranged from {min(times):.2f} to {max(times):.2f} s, "
                    f"with start temperatures {min(start):.1f}–{max(start):.1f} °C. The fixed CPU FP32 batch-8 control "
                    f"ran 180 updates at {', '.join(f'{r:.2f}' for r in controls)} images/s in chronological order. "
                    f"The range was {(max(controls)-min(controls))/median(controls)*100:.1f}% of the control median.\n\n")
        if power and all(s == "USB powered: true" for s in power):
            text.append("The recorded battery snapshots report USB power.\n\n")
    if len(summary) < len(batches):
        text.append("The formal sweep is in progress. Only completed three-repeat batches appear in the table.\n")
        (HERE / "README.md").write_text("".join(text), encoding="utf-8")
        return

    text.append("## On-device compiler and memory measurements\n\n"
                "| Batch | Precision | Timed peak MiB | 24-update peak MiB | Trace/lower s | Compile/load s |\n"
                "|---:|---|---:|---:|---:|---:|\n")
    for b in batches:
        for case in cases:
            runs = [r for r in data["timed"][str(b)] if r["case"] == case]
            r24 = data["numerical_24_steps"][str(b)][case]
            timed = f"{median(r['iree_allocator']['device_bytes_peak']/MIB for r in runs):.2f}" if r24["platform"] == "mali" else "—"
            short = f"{r24['iree_allocator']['device_bytes_peak']/MIB:.2f}" if r24["platform"] == "mali" else "—"
            compile_s = [median(r["training_compile"][f] for r in runs) for f in ("trace_and_lower_s", "compile_and_load_s")]
            text.append(f"| {b} | {case} | {timed} | {short} | {compile_s[0]:.2f} | {compile_s[1]:.2f} |\n")
    text.append("\nLeast-squares model `peak MiB = fixed MiB + slope MiB × batch`. The fixed 24-update cohort "
                "controls the number of preloaded input batches. The timed cohort uses the median allocator peak with a batch-dependent window.\n\n"
                "| Cohort | Precision | Fixed MiB | MiB per image | R² |\n|---|---|---:|---:|---:|\n")
    for cohort in ("24-update", "timed"):
        for case in cases[2:]:
            if cohort == "24-update":
                values = [data["numerical_24_steps"][str(b)][case]["iree_allocator"]["device_bytes_peak"]/MIB for b in batches]
            else:
                values = [median(r["iree_allocator"]["device_bytes_peak"]/MIB for r in data["timed"][str(b)] if r["case"] == case) for b in batches]
            fixed, slope, r2 = memory_fit(batches, values)
            text.append(f"| {cohort} | {case} | {fixed:.2f} | {slope:.2f} | {r2:.4f} |\n")
    reported_peak = max(r["iree_allocator"]["device_bytes_peak"] for r in trials if r["iree_allocator"])
    meminfo = next((r["meminfo_before"] for r in capacity if r.get("meminfo_before")), "")
    mem_total = re.search(r"^MemTotal:\s+(\d+) kB", meminfo, re.M)
    if mem_total:
        text.append(f"\nThe largest completed timing reported {reported_peak/MIB:,.2f} MiB, while Android reported "
                    f"{int(mem_total[1])/1024:,.2f} MiB of total RAM. The fitted coefficients describe the allocator's accounting, "
                    "with no measurement of actual live device-memory peaks. [Allocator source audit](ALLOCATOR.md)\n")
    text.append("\nThe model has 64 patches, width 64, three blocks, four heads and an MLP width of 128. One FP32 `64 × 64` activation is 16 KiB. "
                "Per block, a backpropagation working estimate counts two residual inputs, two normalized outputs, Q/K/V and context "
                "(eight such activations, 128 KiB), attention probabilities (`4 × 64 × 64 × 4`, 64 KiB), and pre/post-GELU tensors "
                "(`2 × 64 × 128 × 4`, 64 KiB). With one mean and inverse standard deviation per token, the seven normalizations add "
                "`7 × 2 × 64 × 4` bytes (3.5 KiB). The normalized `64 × 48` patch input adds 12 KiB and the final residual adds 16 KiB. "
                "The estimate is `3 × 256 + 3.5 + 12 + 16 = 799.5 KiB` per image of distinct values. "
                "Preloading 24 raw uint8 images and int32 labels per batch lane accounts for only `24 × (3,072 + 4)` = 73,824 B per image of batch size.\n\n")
    planned_b16_fp32 = None
    if (HERE / "allocation-plan.json").exists():
        text.append("| Batch | Precision | Training executable transient allocation (MiB) |\n|---:|---|---:|\n")
        for r in read("allocation-plan.json"):
            slots = [a["bytes"] for f in r["functions"] if "@main" in f["function"] for a in f["allocations"]]
            if r["batch"] == 16 and r["precision"] == "fp32" and slots:
                planned_b16_fp32 = sum(slots)
            text.append(f"| {r['batch']} | {r['precision']} | " + (f"{sum(slots)/MIB:.2f}" if slots else "—") + " |\n")
        text.append("\nThese sizes are static Stream allocations emitted by the pinned phone compiler. "
                    "[Allocation instructions and IR fingerprints](allocation-plan.json)\n\n")
    if (HERE / "memory-steps.json").exists():
        control = read("memory-steps.json")
        extended = [r for r in data["timed"]["16"] if r["case"] == "mali-fp32"]
        text.append("| FP32 batch-16 updates | IREE counter (MiB) | Worker training-end VmHWM (MiB) |\n"
                    "|---:|---:|---:|\n")
        for r in control + [extended[0]]:
            if not r.get("iree_allocator"):
                continue
            text.append(f"| {r['steps']} | {r['iree_allocator']['device_bytes_peak']/MIB:.2f} | "
                        f"{r['at_training_end']['worker_bytes']['VmHWM']/MIB:.2f} |\n")
        valid = [r for r in control if r.get("iree_allocator")]
        if len(valid) >= 2:
            a, b = valid[0], valid[-1]
            bytes_per_update = (b["iree_allocator"]["device_bytes_peak"] - a["iree_allocator"]["device_bytes_peak"]) / (b["steps"] - a["steps"])
            input_bytes = 16 * (3072 + 4)
            plan_note = (f"The single-update Stream transient arena is {planned_b16_fp32/MIB:.2f} MiB, "
                         f"or {100*planned_b16_fp32/bytes_per_update:.1f}% of the observed per-update growth. "
                         if planned_b16_fp32 and bytes_per_update > 0 else "")
            text.append(f"\nAt fixed batch 16 the counter grows by {(bytes_per_update)/MIB:.2f} MiB per extra update. "
                        f"Each additional resident batch adds only {input_bytes/MIB:.3f} MiB of logical input data. "
                        + plan_note + "The growth agrees with repeated temporary allocation accounting. Android process RSS and compiler reservations describe different quantities. "
                        "[Step-budget control records](memory-steps.json) · [Vulkan allocator free path](ALLOCATOR.md)\n\n")

    checks = [check for runs in data["numerical_24_steps"].values() for row in runs.values() if row["platform"] == "mali"
              for check in row["checks"].values()]
    text.append(f"## Numerical checks\n\n{sum(c['pass'] for c in checks)}/{len(checks)} Mali checks met the original 24-update tolerances. "
                f"The largest absolute loss difference was {max(c['max_abs_loss_difference'] for c in checks):.4g}, and the largest "
                f"relative checkpoint L2 error was {max(c['checkpoint_relative_l2'] for c in checks):.4g}. "
                "The archive retains independent comparisons against matched-precision CPU and CPU FP32, with unrounded loss series and squared checkpoint norms.\n\n")
    text.append("## Dispatch profiles\n\n")
    text.append("The FLOP counts cover the source matrix multiplies, including both backward passes. "
                "Non-matmul groups are reported by time. Fused epilogues are included in the duration of their dispatch. "
                "The wall–GPU difference includes all work outside timestamped dispatch and copy intervals.\n\n")
    for file in sorted(HERE.glob("profile-*-summary.json")):
        label = file.name.removesuffix("-summary.json")
        r = read(file.name)
        text.append(f"### {label}\n\n{r['count']} dispatches per update over seven synchronized measured updates after one discarded warm-up. "
                    f"The GPU and wall medians were {r['gpu_median_ns']/1e6:.3f} ms and {r['wall_median_ns']/1e6:.3f} ms. "
                    "The wall and GPU medians are from the per-dispatch instrumented run. "
                    f"The effective model-matmul rates were {r['effective_gflops_wall']:.2f} GFLOP/s over wall and "
                    f"{r['effective_gflops_gpu']:.2f} GFLOP/s over timestamped GPU work. "
                    "[Raw timestamps](" + label + "-timestamps.json) · [Full dispatch distribution](" + label + "-dispatch.csv)\n\n")
        text.append("| Group | Dispatches | ms | GPU slot share | Effective GFLOP/s |\n|---|---:|---:|---:|---:|\n")
        for q in r["phases"]:
            rate = f"{q['effective_gflops']:.2f}" if q["effective_gflops"] is not None else "—"
            text.append(f"| {q['category']} | {q['count']} | {q['total_ns']/1e6:.3f} | {100*q['share']:.2f}% | {rate} |\n")
        text.append(f"\nThe parameter dX dispatches with `[N,K]` RHS indexing account for {100*r['logical_transpose_dx_share']:.2f}% of slot medians. "
                    f"Mapped contractions account for {100*r['attributed_flop_per_update']/r['model_matmul_flop_per_update']:.2f}% of source matmul work. "
                    f"The median update has {median(r['explicit_copy_count_per_update']):g} explicit Vulkan buffer copies "
                    f"taking {median(r['explicit_copy_ns_per_update'])/1e6:.3f} ms. The Copy row counts shader dispatches.\n\n")

    if (HERE / "layout-abba.json").exists():
        layout = read("layout-abba.json")
        if "median_images_per_s" in layout:
            text.append(f"## Layout ablation at batch {layout['batch']}\n\n"
                        "A uses the original layout, and B uses `--vit-pack-dx`. The variant preserves the original forward "
                        "rounding, FP32 backward accumulation and dW reduction. It inserts barriers before the dX parameter cast. "
                        "Every sample ran the same number of synchronized updates.\n\n"
                        "| Order | Layout | Window s | Images/s |\n|---:|---|---:|---:|\n")
            for index, row in enumerate(layout["trials"], 1):
                text.append(f"| {index} | {row['layout']} | {row['train_s']:.3f} | {row['examples_per_s']:.2f} |\n")
            a, b = (layout["median_images_per_s"][k] for k in "AB")
            check = layout["numerical_24_steps"]["packed_vs_unpacked"]
            text.append(f"\nThe medians were {a:.2f} images/s for A and {b:.2f} for B ({(b/a-1)*100:+.2f}%). "
                        f"At 24 updates the packed vs original maximum loss difference was {check['max_abs_loss_difference']:.4g}, "
                        f"with final weight relative L2 {check['checkpoint_relative_l2']:.4g}. "
                        "[ABBA samples, packing evidence and CPU numerical comparisons](layout-abba.json)\n\n")
            if "dx_contractions" in layout.get("ir_B", {}):
                baseline, packed = (layout[f"ir_{key}"] for key in "AB")
                text.append(f"The Flow dumps show {baseline['flow_dispatch_count']} dispatches with A and {packed['flow_dispatch_count']} with B. "
                            "The five distinct parameter dX executable shapes change from `[N,K]` to `[K,N]` RHS storage. "
                            "Both layouts use FP16 parameter storage and the `SPIRVBaseVectorize` pipeline for those kernels. "
                            "The timing measures the entire layout rewrite. The contribution of the extra dispatches versus changes inside kernels remains unmeasured.\n\n")

    fastest = max((r for r in summary if r["best"]["mali"]), key=lambda r: r["medians_images_per_s"][r["best"]["mali"]])
    r = fastest["medians_images_per_s"]
    mali, cpu = (r[fastest["best"][d]] for d in ("mali", "cpu"))
    ratio_peak = max((r for r in summary if r["mali_over_cpu"] is not None), key=lambda r: r["mali_over_cpu"])
    text.append(f"## Prediction check\n\nThe fastest qualified Mali case was **{mali:.2f} images/s** at batch {fastest['batch']}, "
                f"or **{mali*MATMUL_FLOP_PER_IMAGE/1e9:.2f} effective end-to-end matmul GFLOP/s**. "
                f"The same-batch CPU baseline was **{cpu:.2f} images/s**, giving **{mali/cpu:.2f}×**. "
                f"This metric counts two operations per MAC, with {MATMUL_FLOP_PER_IMAGE:,} matmul FLOPs per training image. "
                "It includes both matmul gradients except for the patch-embedding input gradient, which is unnecessary for training.\n")
    if 32 in batches and 64 in batches:
        at_batch = {row["batch"]: row for row in summary}
        rate32, rate64 = (at_batch[b]["medians_images_per_s"].get(at_batch[b]["best"]["mali"]) for b in (32, 64))
        if rate32 is not None and rate64 is not None:
            text.append(f"\nThe median rose from {rate32:.2f} to {rate64:.2f} images/s between batch 32 and 64 "
                        f"({(rate64/rate32-1)*100:+.1f}%). The largest best-to-best ratio was "
                        f"**{ratio_peak['mali_over_cpu']:.2f}× at batch {ratio_peak['batch']}**. "
                        "The CPU baseline strengthens as batch grows, so the batch at peak Mali throughput can have a lower ratio.\n")
    samples = [t["examples_per_s"] for t in data["timed"][str(fastest["batch"])] if t["case"] == fastest["best"]["mali"]]
    text.append(f"\nThe three Mali samples at the fastest batch were {', '.join(f'{x:.2f}' for x in samples)} images/s. "
                "The controls and launch temperatures describe the experimental conditions. They do not isolate clock frequency or scheduling effects.\n")
    text.append("\nThe follow-up reports whole-step timestamps and the wall-only dispatch slopes separately. "
                "The legacy difference between wall time and summed dispatch timings contains GPU gaps, host work and profiler effects. "
                "[Follow-up results](followup/README.md)\n\n"
                "## Unexplained\n\n"
                "The driver or frequency mechanism behind the tiny-chain timing anomaly and the between-run variation in the unpacked "
                "ABBA baselines remain unresolved. Actual peak live memory has yet to be measured. "
                "[Follow-up evidence and limitations](followup/README.md#unexplained)\n")
    (HERE / "README.md").write_text("".join(text), encoding="utf-8")


if __name__ == "__main__":
    render()
