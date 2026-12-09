"""Compute the follow-up tables from the measurements and compiler evidence."""
import csv
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
MIB = 2**20


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def fit(x, y):
    coeff = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0]
    predicted = coeff[0] + coeff[1] * np.asarray(x)
    return (float(coeff[0]), float(coeff[1]), float(1 - np.sum((y - predicted)**2) / np.sum((y - np.mean(y))**2)))


def timing():
    raw = read("micro-bracket.json")
    groups = {}
    for r in raw["rows"]:
        assert raw["verification"][f"{r['elements']}-{r['requested']}"]["compiled_dispatch_count"] == r["requested"]
        groups.setdefault((r["elements"], r["mode"]), []).append(r)
    text = ["## Timestamp calibration\n\n",
            "Each Flow dispatch reads the preceding output and computes `x*x + 0.125`. "
            "The phone compiler's executable-configuration dump verifies the dispatch count for every chain. "
            "The whole mode writes a single timestamp pair around the invocation. Detail adds a pair around each dispatch "
            "or explicit copy. The legacy logging control also emits one line per dispatch. "
            "Fit ordinary least squares to each N's median synchronized wall time after three warm-ups. "
            "The intercept covers constant costs in this launch path. The slope includes shader work and "
            "the cost of recording and executing dependent dispatches. [Raw timings and compiler counts](micro-bracket.json)\n\n",
            "| Tensor | Mode | Intercept ms | c µs/dispatch | R² |\n|---|---|---:|---:|---:|\n"]
    fits = {}
    for elements in (256, 262144):
        for mode in ("off", "whole", "detail"):
            rows = groups.get((elements, mode), [])
            if len(rows) < 6:
                continue
            x = [r["requested"] for r in rows]
            y = [median(s["wall_ns"] for s in r["samples"]) / 1e6 for r in rows]
            p = fit(x, y)
            fits[elements, mode] = p
            text.append(f"| {elements*4 // 1024} KiB | {mode} | {p[0]:.3f} | {p[1]*1000:.2f} | {p[2]:.4f} |\n")
    for elements in (256, 262144):
        if not all((elements, mode) in fits for mode in ("off", "whole", "detail")):
            continue
        off, whole, detail = (fits[elements, mode] for mode in ("off", "whole", "detail"))
        text.append(f"\nFor {elements*4//1024} KiB, detail minus off is **{(detail[1]-off[1])*1000:+.2f} µs per dispatch**. "
                    f"Detail minus whole is **{(detail[1]-whole[1])*1000:+.2f} µs per dispatch**. "
                    "These are signed differences between timing modes. They include query recording, readback and scheduling effects.\n")
    if (256, "detail-log") in groups:
        row = groups[256, "detail-log"][0]
        regular = next(r for r in groups[256, "detail"] if r["requested"] == row["requested"])
        delta = median(q["wall_ns"] for q in row["samples"]) - median(q["wall_ns"] for q in regular["samples"])
        text.append(f"\nAt N={row['requested']}, adding legacy per-dispatch stderr logging changed the wall median by {delta/1e6:+.3f} ms. "
                    "This is a one-shape difference measured with the same timestamp pairs.\n")
    if (256, "whole") in fits:
        rows = groups[256, "whole"]
        _, gpu_slope, _ = fit([r["requested"] for r in rows], [median(s["gpu_ns"][0] for s in r["samples"])/1e6 for r in rows])
        text.append(f"\nThe tiny-chain whole GPU slope is {1000*gpu_slope:.2f} µs/dispatch. "
                    "This separately measures the dependency chain and GPU work inside the bracket.\n")
    if all((262144, mode) in fits for mode in ("off", "whole", "detail")):
        text.append("\n| 1 MiB chain N | Off wall ms | Whole wall ms | Detail wall ms |\n|---:|---:|---:|---:|\n")
        medium = {(r["requested"], r["mode"]): median(s["wall_ns"] for s in r["samples"]) / 1e6
                  for r in raw["rows"] if r["elements"] == 262144}
        for n in (1, 10, 50, 100, 200, 400):
            text.append(f"| {n} | " + " | ".join(f"{medium[n, m]:.3f}" for m in ("off", "whole", "detail")) + " |\n")
        text.append("\nEvery chain dispatch loads and stores its full tensor. The larger slope includes that additional GPU work and memory traffic. "
                    "The capture supplies no cache or DRAM counters to break those costs down.\n")
    text.append("\n")
    return text, fits


def interleaved():
    data = read("interleaved.json")
    text = ["## Interleaved 1 KiB anomaly check\n\n",
            "| N | Off median [range], ms | Whole median [range], ms | Detail median [range], ms |\n"
            "|---:|---:|---:|---:|\n"]
    times = {mode: [] for mode in ("off", "whole", "detail")}
    for n, group in sorted(data.items(), key=lambda row: int(row[0])):
        cells = []
        for mode in times:
            samples = [r["wall_ns"]/1e6 for r in group["samples"] if r["mode"] == mode]
            times[mode].append(median(samples))
            cells.append(f"{median(samples):.3f} [{max(samples)-min(samples):.3f}]")
        text.append(f"| {n} | " + " | ".join(cells) + " |\n")
    x = sorted(map(int, data))
    off_slope = None
    for mode, y in times.items():
        a, b, r2 = fit(x, y)
        if mode == "off":
            off_slope = b
        text.append(f"\nThe interleaved {mode} fit has c **{b*1000:.2f} µs/dispatch**, intercept {a:.3f} ms and R² {r2:.4f}.")
    gpu_temperatures = [r[k]["thermal_celsius"]["GPU"] for group in data.values() for r in group["samples"]
                        for k in ("before", "after")]
    text.append(f"\n\nThe GPU HAL sensor ranged from {min(gpu_temperatures):.2f} to {max(gpu_temperatures):.2f} °C across these samples.")
    temp400 = {mode: median(r["before"]["thermal_celsius"]["GPU"] for r in data["400"]["samples"] if r["mode"] == mode)
               for mode in times}
    text.append(f" At N=400, launch medians were {temp400['off']:.2f} °C off and {temp400['whole']:.2f} °C whole. "
                "The slower mode started cooler in this comparison.")
    text.append("\n\nThe raw records contain GPU-node reads and HAL temperatures immediately before and after every sample. "
                "The shell could not read the sysfs frequency nodes. Perfetto accepted the GPU frequency tracepoint but emitted no frequency "
                "events during these captures. Both modes follow the same diagnostic runtime queue submission and blocking timeline "
                "semaphore wait in pinned IREE `vulkan_device.cc` and `native_semaphore.cc`. Whole adds reset/write commands and reads "
                "queries on command-buffer release with no Vulkan WAIT bit. "
                "[Interleaved samples](interleaved.json) · [Frequency trace audit](frequency-audit.json) · [Timestamp hooks](build_diagnostic.py)\n\n")
    if (HERE / "interleaved-queue.json").exists():
        group = read("interleaved-queue.json")["400"]["samples"]
        text.append("| N=400 mode | Wall ms | Record ms | Submit ms | Semaphore wait ms | Release ms |\n"
                    "|---|---:|---:|---:|---:|---:|\n")
        phase_medians = {}
        for mode in times:
            samples = [r for r in group if r["mode"] == mode]
            phase = [median(sum(c[i] for c in row["queue_phase_ns"]) for row in samples)/1e6 for i in range(4)]
            phase_medians[mode] = phase
            wall = median(r["wall_ns"] for r in samples)/1e6
            text.append(f"| {mode} | {wall:.3f} | " + " | ".join(f"{v:.3f}" for v in phase) + " |\n")
        off, whole = (phase_medians[k] for k in ("off", "whole"))
        text.append(f"\nOff exceeds whole by {off[1]-whole[1]:.2f} ms inside submission and {off[2]-whole[2]:.2f} ms inside "
                    f"the blocking semaphore wait, using differences of phase medians. Recording differs by {off[0]-whole[0]:.2f} ms. "
                    "These timings bracket the unchanged IREE calls in a separate worker. They locate the anomaly in the driver-side "
                    "submission and completion path. They cannot distinguish GPU frequency from driver scheduling inside that path. "
                    "[Raw queue phase samples](interleaved-queue.json)\n\n")
    return text, off_slope


def whole_model(slope):
    text = ["## Tiny ViT with one timestamp pair\n\n",
            "| Batch | Off wall ms | Whole wall ms | Whole GPU ms | Paired wall − GPU ms | Tiny-chain off c × 193 ms |\n"
            "|---:|---:|---:|---:|---:|---:|\n"]
    sources = []
    comparisons = []
    original = {r["batch"]: r for r in read("../sweep-results.json")["summary"]}
    for batch in (16, 64):
        paths = [f"b{batch}-mixed-base-{m}-r{i}.json" for i, m in enumerate(("off","whole","whole","off"), 1)]
        if not all((HERE / p).exists() for p in paths):
            continue
        rows = [read(p)["samples"] for p in paths]
        a, b = rows[0]+rows[3], rows[1]+rows[2]
        off = median(q["wall_ns"] for q in a) / 1e6
        wall = median(q["wall_ns"] for q in b) / 1e6
        gpu = median(q["gpu_ns"][0] for q in b) / 1e6
        residual = median(q["wall_ns"] - q["gpu_ns"][0] for q in b) / 1e6
        text.append(f"| {batch} | {off:.3f} | {wall:.3f} | {gpu:.3f} | {residual:.3f} | {slope*193:.3f} |\n")
        sources.append(" · ".join(f"[Batch {batch} {p.split('-')[-2]} {p[-7:-5]}]({p})" for p in paths))
        formal = 1000 * batch / original[batch]["medians_images_per_s"]["mali-mixed"]
        comparisons.append(f"batch {batch} {off:.2f} ms versus {formal:.2f} ms ({(off/formal-1)*100:+.1f}%)")
    text.append("\nABBA uses off, whole, whole, off. Each trial has one discarded warm-up and fifteen training updates. "
                "The columns use pooled medians for their mode, with a per-update subtraction before taking the residual median. "
                "The latter still includes the timestamp pair, shared blocking wait and submission path. The tiny-chain wall slope "
                "also includes GPU work, and the training graph uses different dispatches and dependencies. Its product with the "
                "compiled ViT dispatch count is a comparison scale.\n\n" + "\n\n".join(sources) + "\n\n")
    if comparisons:
        text.append("Short wall-only runs versus the formal wall time (`1000 × batch / img/s`) gave " + " and ".join(comparisons) + ". "
                    "These comparisons combine different update windows and campaigns, so they describe run-to-run variation. "
                    "[Formal throughput inputs](../sweep-results.json)\n\n")
    return text


def memory():
    return ["## Live memory\n\nActual live device-memory peaks have yet to be measured. The original "
            "allocator counter includes freed buffers. [Pinned-source audit](../ALLOCATOR.md)\n\n"]


def layout():
    paths = [f"b64-mixed-{k}-detail-summary.json" for k in ("base", "packed")]
    if not all((HERE / p).exists() for p in paths):
        return []
    a, b = map(read, paths)
    signatures = {}
    for side in ("base", "packed"):
        name = f"b64-mixed-{side}-detail"
        kernels = read(f"{name}-codegen.json")["executables"]
        with (HERE / f"{name}-dispatch.csv").open(encoding="utf-8", newline="") as source:
            for slot in csv.DictReader(source):
                signature = re.sub(r"^main_dispatch_\d+_", "", slot["dispatch"])
                row = signatures.setdefault(signature, {"signature": signature, "base": [], "packed": []})
                entry = kernels[slot["dispatch"]]
                row[side].append({"slot": int(slot["slot"]), "dispatch": slot["dispatch"], "category": slot["category"],
                                  "median_ns": int(slot["median_ns"]), "pipeline": entry["pipeline"],
                                  "tile_sizes": [m for line in entry["lowering"] for m in re.findall(r"tile_sizes = (\[\[.*?\]\])", line)]})
    for row in signatures.values():
        row["delta_ns"] = sum(q["median_ns"] for q in row["packed"]) - sum(q["median_ns"] for q in row["base"])
    ranked = sorted(signatures.values(), key=lambda r: r["delta_ns"], reverse=True)
    (HERE / "layout-deltas.json").write_text(json.dumps(ranked, indent=2) + "\n", encoding="utf-8")
    text = ["## Batch 64 layout ablation profile\n\n",
            "| Group | Original dispatches | Packed dispatches | Original ms | Packed ms | Δ ms |\n"
            "|---|---:|---:|---:|---:|---:|\n"]
    for x, y in zip(a["phases"], b["phases"], strict=True):
        assert x["category"] == y["category"]
        text.append(f"| {x['category']} | {x['count']} | {y['count']} | {x['total_ns']/1e6:.3f} | "
                    f"{y['total_ns']/1e6:.3f} | {(y['total_ns']-x['total_ns'])/1e6:+.3f} |\n")
    text.append(f"\nThe difference of the synchronized wall medians is {(b['wall_median_ns']-a['wall_median_ns'])/1e6:.3f} ms. "
                f"The difference of median summed GPU intervals is {(b['gpu_median_ns']-a['gpu_median_ns'])/1e6:.3f} ms. "
                "Group times sum the slot medians from the profiling runs, so their differences need not sum to the difference "
                "of the median per-step totals. [Original raw distribution](b64-mixed-base-detail-dispatch.csv) · "
                "[Packed raw distribution](b64-mixed-packed-detail-dispatch.csv)\n\n")
    text.append("| Largest positive deltas by compiled name suffix | Base / packed calls | Delta ms | Pipeline (base → packed) |\n"
                "|---|---|---:|---|\n")
    for row in ranked[:8]:
        pipeline = [", ".join(sorted({r["pipeline"] or "unavailable" for r in row[k]})) or "—" for k in ("base", "packed")]
        text.append(f"| `{row['signature']}` | {len(row['base'])} / {len(row['packed'])} | {row['delta_ns']/1e6:+.3f} | "
                    f"{pipeline[0]} → {pipeline[1]} |\n")
    text.append("\nThe suffix comparison strips compiler-assigned dispatch ordinals. A split or fused kernel can change its suffix, "
                "so timings remain per executable occurrence and the complete records retain both sides. "
                "[Per-dispatch comparison and tiles](layout-deltas.json) · [Base compiler evidence](b64-mixed-base-detail-codegen.json) · "
                "[Packed compiler evidence](b64-mixed-packed-detail-codegen.json)\n\n")
    abba = read("../layout-abba.json")["median_images_per_s"]
    abba_delta = 64_000 * (1 / abba["B"] - 1 / abba["A"])
    text.append(f"The original wall-only ABBA increased time by {abba_delta:.2f} ms/update, calculated as `1000 × batch × (1/B − 1/A)`. "
                "The two detail profiles are separate runs with timestamp and logging effects. Their time differences explain where "
                "the observed GPU time went in those profiles. [Wall-only ABBA](../layout-abba.json)\n\n")
    text.append("The five parameter dX shapes keep `SPIRVBaseVectorize` and their original tile choices. For example, "
                "`4096×128×64` keeps `[[8,32],[4,4],[0,0,4]]`. Its base `main_dispatch_103` writes both the gradient and a "
                "transposed activation in one generic epilogue. The packed executable writes just the gradient there and emits "
                "a separate `transpose_4096x128_f32`. The wider profile has more copy and LayerNorm dispatches, and several "
                "unchanged-shape dW and forward matmuls also take longer. The dX scalar-pipeline hypothesis does not match the codegen. "
                "[Base and packed paired shapes, tiles and timing](layout-deltas.json)\n\n"
                "The MLP packs one `1024×1024` FP16 weight whose original output-column stride was 2,048 bytes. The weight reuse "
                "inside that large GEMM paid for the extra transpose in the standalone probe. Tiny ViT applies packing to narrower "
                "projections across the model. Its parameter dX reduction widths are 10, 64, 128 and 192, giving 20–384-byte strides "
                "with FP16 storage. The smaller stride to remove and the observed loss of activation fusion leave less room for packed "
                "weight reads to pay off. The custom VJP and barrier were tested together. "
                "[MLP measured comparison](../../../../OPTIMIZATION_LOG.md#change-the-input-gradient-layout) · "
                "[Tiny ViT layout evidence](../layout-abba.json)\n\n")
    return text


def render():
    times, fits = timing()
    text = ["# Tiny ViT follow-up on the vivo Y36m\n\n",
            "All graphs compiled and ran on the phone. The follow-up probes use an opt-in diagnostic build, "
            "and the formal throughput measurements use the normal worker. Timing records include run-boundary "
            "thermal and battery snapshots. [Reproduction](REPRODUCE.md)\n\n"]
    checks, slope = interleaved()
    text += times + checks + whole_model(slope) + memory() + layout()
    historical = read("../layout-abba.json")
    original = [r["examples_per_s"] for r in historical["trials"] if r["layout"] == "A"]
    text.append("## Unexplained\n\n"
                "- The frequency/driver cause of the tiny-chain off anomaly remains unresolved. The formal throughput data are directly observed off-mode wall times, so this test supplies no correction to apply to them.\n"
                f"- The unpacked ABBA samples went from {original[0]:.2f} to {original[1]:.2f} images/s "
                f"({(original[1]/original[0]-1)*100:+.1f}% relative to the first). Their HAL launch temperatures were similar. "
                "The experiment has no GPU frequency or scheduler trace to identify the cause. "
                "[ABBA records](../layout-abba.json)\n"
                "- Whole-bracket residuals contain combined host costs. Their attribution to individual stages is unmeasured. "
                "[Whole timestamp measurements](#tiny-vit-with-one-timestamp-pair)\n"
                "- Individual effects of the custom VJP and the barrier were not isolated. The detail-mode wall difference outside "
                "the GPU interval sums and the slowdown of unchanged-shape matmuls remain unassigned. "
                "[Layout comparison](#batch-64-layout-ablation-profile)\n"
                "- Actual live device-memory peaks have yet to be measured. "
                "[Memory methods](#live-memory)\n")
    (HERE / "README.md").write_text("".join(text), encoding="utf-8")


if __name__ == "__main__":
    render()
