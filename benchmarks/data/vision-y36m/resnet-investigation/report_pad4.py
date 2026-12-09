"""Render the preprint-facing pad4 tables from the archived trial records."""

import csv
import json
from statistics import median

from analyze_dispatch16 import HERE
from analyze_im2col import PAD4


TIMED_CASES = ("cpu-native", "cpu-im2col-pad4", "mali-im2col-pad4")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def first_difference(row, reference, config):
    for step, (x, y) in enumerate(zip(row["training_loss"], reference["training_loss"], strict=True), 1):
        if abs(x - y) > config["loss_atol"] + config["loss_rtol"] * abs(y):
            return step
    return None


def update_im2col(evolution, phases, gpu, wall):
    from report_im2col import render

    render()
    vanilla = table(HERE / "dispatch16.csv")
    im2col = table(HERE / "dispatch16-im2col.csv")

    def effective_rate(rows, stage, op):
        selected = [r for r in rows if r["stage"] == stage and r["operation"] == op]
        return sum(int(r["effective_flop"]) for r in selected) / sum(int(r["median_ns"]) for r in selected)

    old_dw = int(next(r for r in im2col if r["slot"] == "193")["median_ns"]) / 1e6
    remaining_gpu = sum(int(r["median_ns"]) for r in im2col) / 1e6 - old_dw
    remaining_wall = 16_000 / evolution[2][1] - old_dw
    with (HERE / "IM2COL.md").open("a", encoding="utf-8") as out:
        out.write(f"""
## Conclusion: batch 16 through all four Mali paths

The spatial forward kernels rise from {effective_rate(vanilla, 'Forward', 'convolution'):.2f} to {effective_rate(im2col, 'Forward', 'spatial matmul'):.2f} effective GFLOP/s, and dX rises from {effective_rate(vanilla, 'dX', 'convolution'):.2f} to {effective_rate(im2col, 'dX', 'spatial matmul'):.2f}. Subtracting the old {old_dw:.2f} ms stem dW from the im2col profile leaves **{remaining_gpu:.2f} ms of GPU intervals**. Subtracting the same interval from the round-2 uninstrumented wall time gives **{remaining_wall:.2f} ms per update, or {16_000/remaining_wall:.1f} images/s**. This is the wall-time counterfactual behind the 150 images/s forecast, with all other work held fixed.

| Path | FP32 images/s | Measurement |
|---|---:|---|
""")
        for label, rate, method in evolution:
            out.write(f"| {label} | {rate:.2f} | {method} |\n")
        out.write(f"""
The pad4 timestamp profile leaves **{phases['Forward']:.2f} ms forward, {phases['dX']:.2f} ms dX, {phases['dW']:.2f} ms dW and {phases['Other']:.2f} ms other** in the sum of per-slot medians. The median per-update GPU total is **{gpu:.2f} ms**, with synchronized wall time **{wall:.2f} ms**. The **{wall-gpu:.2f} ms** residual belongs to the per-dispatch profile. Calibration shows that timing mode changes execution time, and the gap also includes host work and GPU intervals between shaders. [Pad4 formal trials and numerical checks](pad4/PAD4.md) · [Full timestamp profile](pad4/dispatch16-im2col-pad4.md) · [Timing calibration](../vit-sweep/followup/README.md#timestamp-calibration)
""")


def main():
    data = load(PAD4 / "pad4-results.json")
    older = load(HERE / "im2col-round2-results.json")
    prior = next(r for r in load(HERE / "investigation-results.json")["unprofiled_24_updates"] if r["batch"] == 16)
    manifest = data["manifest"]
    fingerprints = {path.rsplit("/", 1)[-1]: sha for sha, path in
                    (line.split() for line in (PAD4 / "dispatch16-fingerprints.txt").read_text(encoding="utf-16").splitlines())}
    for name in ("vision_models.py", "vision_trial.py"):
        assert fingerprints[name] == manifest["source_sha256"][name]
    assert fingerprints["libIREECompiler.so"] == manifest["runtime_sha256"]["libIREECompiler.so"]
    assert len(data["timed"]) == len(data["short"]) == 3
    all_trials = [r for b in data["timed"] for r in b["trials"]]
    assert len(all_trials) == 27 and min(r["train_s"] for r in all_trials) >= manifest["min_training_s"]
    assert max(r["thermal_before"]["celsius"][c] for r in all_trials for c in ("CPU", "GPU")) <= manifest["max_start_c"]
    assert all(r["thermal_before"]["status"] == 0 for r in all_trials)
    for batch in data["timed"]:
        for repeat in range(1, manifest["repeats"] + 1):
            offset = (repeat - 1 + (2, 8, 16).index(batch["batch"])) % len(TIMED_CASES)
            assert tuple(r["case"] for r in batch["trials"] if r["repeat"] == repeat) == TIMED_CASES[offset:] + TIMED_CASES[:offset]
        for case in TIMED_CASES:
            samples = [r for r in batch["trials"] if r["case"] == case]
            assert len(samples) == manifest["repeats"]
            assert all(abs(r["examples_per_s"] - batch["batch"] * batch["steps"] / r["train_s"]) < 1e-9 for r in samples)
            assert median(r["examples_per_s"] for r in samples) == batch["median_images_per_s"][case]
    b16 = next(b for b in data["timed"] if b["batch"] == 16)
    previous16 = next(b for b in older["batches"] if b["batch"] == 16)
    latest = b16["median_images_per_s"]["mali-im2col-pad4"]
    old_rate = previous16["median_images_per_s"]["mali-im2col"]
    evolution = [
        ("Split-convolution workaround", prior["prior_split_mali"]["examples_per_s"], "Earlier 24 updates"),
        ("Ungrouped convolution", prior["native_mali"]["examples_per_s"], "Earlier 24 updates"),
        ("Im2col", old_rate, f"{previous16['steps']} updates per repeat"),
        ("Im2col pad4", latest, f"{b16['steps']} updates per repeat"),
    ]
    isolated = load(PAD4 / "stem-dispatch-results.json")["median_gpu_ns"]
    old_dw = next(r for r in table(HERE / "dispatch16-im2col.csv") if r["slot"] == "193")
    dispatch = table(PAD4 / "dispatch16-im2col-pad4.csv")
    new_dw = next(r for r in dispatch if r["slot"] == "193")
    phases = {phase: sum(int(r["median_ns"]) for r in dispatch if r["stage"] == phase) / 1e6
              for phase in ("Forward", "dX", "dW", "Other")}
    profile = load(PAD4 / "dispatch16-im2col-pad4.json")
    assert len(dispatch) == 194 and len(profile["steps"]) == 7
    gpu = median(sum(cb[3] for cb in s["command_buffers"]) for s in profile["steps"]) / 1e6
    wall = median(s["wall_ns"] for s in profile["steps"]) / 1e6
    start = [r["thermal_before"]["celsius"][x] for r in all_trials for x in ("CPU", "GPU")]
    duration = [r["train_s"] for r in all_trials]
    comparisons = ("against_padded_cpu", "against_native_cpu", "against_unpadded_mali", "against_unpadded_cpu")
    short = [r[k] for r in data["short"] for k in comparisons]
    passed = sum(r["loss_pass"] and r["weights_pass"] for r in short)

    parts = [f"""# ResNet-8 stem pad4 on the vivo Y36m

The FP32 im2col variant appends one zero-valued input channel after image normalization and inserts zero weights at the matching stem channel. The original stem weights and the initialization of all subsequent layers are preserved. The stem's lowered dW GEMM changes from `16 × 27 × 16384` to `16 × 36 × 16384` in M, N, K order. The 27 and 36 values are N for dW and K for the stem forward matmul.

## Throughput

One discarded warm-up per trial, three fresh repeats per configuration and rotating order. The timer excludes compilation, warm-up, validation and checkpoint readback. The original {manifest['cooldown_s']} s cooling period and {manifest['max_start_c']} °C launch cap apply. Observed start temperatures were {min(start):.1f}–{max(start):.1f} °C, and timing windows were {min(duration):.2f}–{max(duration):.2f} s. The starting battery snapshot records USB power. [Unrounded trials and conditions](pad4-results.json)

| Batch | Updates | CPU native img/s | CPU im2col-pad4 img/s | Mali im2col-pad4 img/s | Fastest CPU baseline | Mali / CPU |
|---:|---:|---:|---:|---:|---|---:|
"""]
    for b in data["timed"]:
        r = b["median_images_per_s"]
        fastest = max(TIMED_CASES[:2], key=r.__getitem__)
        parts.append(f"| {b['batch']} | {b['steps']} | {r['cpu-native']:.2f} | {r['cpu-im2col-pad4']:.2f} | "
                     f"{r['mali-im2col-pad4']:.2f} | {fastest} | {r['mali-im2col-pad4']/r[fastest]:.3f}× |\n")
    parts.append("\nEach CPU baseline uses the faster of the two configurations from this campaign.\n\n"
                 "## Numerical controls and long batch-2 drift\n\n")
    parts.append(f"At 24 updates, **{passed}/{len(short)}** comparisons met the original loss and weight tolerances. "
                 f"The maximum absolute loss difference was {max(q['max_absolute_loss_error'] for q in short):.4g}, "
                 f"and the maximum final weight relative L2 error was {max(q['relative_l2'] for q in short):.4g}. "
                 "The comparison removes the appended zero channel before comparing differently sized checkpoints. "
                 f"The maximum absolute added-channel weight was {max(q['max_abs_added_channel_weight'] for q in short):.4g}.\n\n")
    labels = ("CPU im2col-pad4", "CPU native", "Mali im2col", "CPU im2col")
    parts.append("| Batch | Mali im2col-pad4 reference | Max absolute loss difference | Final weight relative L2 |\n"
                 "|---:|---|---:|---:|\n")
    for batch in data["short"]:
        for label, key in zip(labels, comparisons, strict=True):
            q = batch[key]
            parts.append(f"| {batch['batch']} | {label} | {q['max_absolute_loss_error']:.4g} | {q['relative_l2']:.4g} |\n")
    parts.append("\n")
    parts.append("| Batch-2 long run | Repeat | First loss departure vs CPU native | First departure vs same CPU algorithm | Final validation loss | Validation accuracy |\n"
                 "|---|---:|---:|---:|---:|---:|\n")
    for origin, campaign, config, cpu_algo in (("Round 2", older["batches"], older["manifest"], "cpu-im2col"),
                                                ("Pad4", data["timed"], manifest, "cpu-im2col-pad4")):
        trials = next(b for b in campaign if b["batch"] == 2)["trials"]
        for r in trials:
            native = next(x for x in trials if x["case"] == "cpu-native" and x["repeat"] == r["repeat"])
            like = next(x for x in trials if x["case"] == cpu_algo and x["repeat"] == r["repeat"])
            first_native = first_difference(r, native, config) if r is not native else None
            first_same = first_difference(r, like, config) if r["case"].startswith("mali") else None
            val = r["validation"]
            parts.append(f"| {origin} {r['case']} | {r['repeat']} | {first_native or '—'} | {first_same or '—'} | "
                         f"{val['loss']:.6f} | {100*val['accuracy']:.2f}% |\n")
    parts.append("\nA departure is the first update beyond the original absolute-plus-relative loss tolerance. "
                 "The validation metrics use the same 128 fixed CIFAR-10 examples. "
                 "These long, small-batch trajectories are sensitive to FP32 evaluation order. Both im2col devices departed early from "
                 "the native-convolution reference in Round 2, and the same-algorithm pair departed later. This timing is consistent "
                 "with accumulation-order sensitivity. [Round 2 same-algorithm comparisons](im2col-round2-same-algorithm.json)\n\n")

    parts.append("## Batch 16 evolution\n\n| Mali path | Images/s | Measurement |\n|---|---:|---|\n")
    parts.extend(f"| {label} | {rate:.2f} | {protocol} |\n" for label, rate, protocol in evolution)
    parts.append(f"""
The isolated stem dW goes from **{isolated['27']/1e6:.3f} to {isolated['36']/1e6:.3f} ms** over seven alternating timed calls per shape after warm-up. The full graph's corresponding per-slot median goes from **{int(old_dw['median_ns'])/1e6:.3f} to {int(new_dw['median_ns'])/1e6:.3f} ms**. The on-device compiler selects `SPIRVBaseVectorize`, workgroup `[1, 16, 1]`, with tiles `[[16, 4], [1, 4], [0, 0, 4]]` for the padded stem. [Isolated timestamps](stem-dispatch-results.json) · [Complete M/N/K list and per-dispatch configuration](matmul-alignment.csv) · [Exact compiler records](codegen.json)

The seven-step batch-16 timestamp profile has a median of **{gpu:.3f} ms** for summed GPU intervals and **{wall:.3f} ms** for synchronized wall time. The slot medians attributed to forward, dX, dW and other are **{phases['Forward']:.3f}, {phases['dX']:.3f}, {phases['dW']:.3f} and {phases['Other']:.3f} ms**. The difference of the per-update medians is **{wall-gpu:.3f} ms** outside the measured dispatch intervals. The residual combines query and logging effects, host work and GPU intervals between shaders. The model source, compiler and batch-16 StableHLO fingerprints match the formal run. [Profile and top five rows](dispatch16-im2col-pad4.md) · [Timing calibration](../../vit-sweep/followup/README.md#timestamp-calibration)

The isolated padded dispatch takes {isolated['36']/2e6:.2f}× the 2 ms estimate, and the batch-16 formal median is **{latest:.2f} img/s** against the 140 img/s estimate. Batch 16 reaches **{100*latest/max(b16['median_images_per_s'][case] for case in TIMED_CASES[:2]):.1f}%** of the same-campaign CPU baseline. The trace locates the remaining GPU time in dX and dW. GPU cache behavior and the breakdown of the time outside timestamp intervals remain unmeasured.
""")
    alignment = table(PAD4 / "matmul-alignment.csv")
    parts.append("\n## Matmul alignment audit\n\n| Batch | Dispatch | M × N × K | Axis not divisible by 4 | Pipeline |\n"
                 "|---:|---|---|---|---|\n")
    for row in alignment:
        if row["unaligned"]:
            parts.append(f"| {row['batch']} | `{row['dispatch']}` | {row['m']} × {row['n']} × {row['k']} | "
                         f"{row['unaligned']} | `{row['pipeline']}` |\n")
    parts.append(f"\nThe full audit includes all {len(alignment)} executed matmul slots, including repeats of the same executable. "
                 "[Complete alignment CSV](matmul-alignment.csv)\n\n## Files in this archive\n\n")
    parts.extend(f"- [{p.name}]({p.name})\n" for p in sorted(PAD4.iterdir()) if p.is_file() and p.name != "PAD4.md")
    (PAD4 / "PAD4.md").write_text("".join(parts), encoding="utf-8")
    update_im2col(evolution, phases, gpu, wall)


if __name__ == "__main__":
    main()
