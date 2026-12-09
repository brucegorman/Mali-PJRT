"""Archive an accepted im2col campaign and render the comparison from its data."""

import argparse
import csv
import json
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
CASES = ("cpu-native", "cpu-im2col", "mali-im2col")


def archive(scratch):
    source = scratch / "round2.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    assert {row["batch"] for row in data["batches"]} == {2, 8, 16}
    for row in data["batches"]:
        batch = row["batch"]
        export = scratch / f"b{batch}-s{row['steps']}-training.mlir"
        assert b"stablehlo.convolution" not in export.read_bytes()
        if batch == 16:
            assert export.read_bytes() == (HERE / "dispatch16-im2col-stablehlo.mlir").read_bytes()
        else:
            shutil.copyfile(export, HERE / f"im2col-b{batch}-stablehlo.mlir")
    shutil.copyfile(source, HERE / "im2col-round2-results.json")


def render():
    data = json.loads((HERE / "im2col-round2-results.json").read_text(encoding="utf-8"))
    with (HERE / "dispatch16-im2col.csv").open(encoding="utf-8", newline="") as source:
        dispatches = list(csv.DictReader(source))
    native = json.loads((HERE / "investigation-results.json").read_text(encoding="utf-8"))
    native16 = next(r for r in native["unprofiled_24_updates"] if r["batch"] == 16)
    cases = data["batches"]
    manifest = data["manifest"]
    trials = [r for b in cases for r in b["trials"]]
    assert len(trials) == 27 and all(r["train_s"] >= manifest["minimum_training_s"] for r in trials)
    start = [r["thermal_before"]["celsius"][key] for r in trials for key in ("CPU", "GPU")]
    end = [r["thermal_after"]["celsius"][key] for r in trials for key in ("CPU", "GPU")]
    assert all(r["thermal_before"]["status"] == 0 for r in trials)
    fastest, longest = min(r["train_s"] for r in trials), max(r["train_s"] for r in trials)
    b16 = next(r for r in cases if r["batch"] == 16)
    measured = b16["median_images_per_s"]["mali-im2col"]
    comparison = native16["native_mali"]["examples_per_s"]
    check24 = json.loads((HERE / "im2col-check24.json").read_text(encoding="utf-8"))
    short = [r["quality_vs_cpu_native"] for case in check24 for r in case["im2col"]]
    short_pass = sum(q["loss_pass"] and q["weights_pass"] for q in short)
    short_loss = max(q["max_absolute_loss_error"] for q in short)
    short_weights = max(q["relative_l2"] for q in short)
    stem = next(r for r in dispatches if r["slot"] == "193")
    stem_forward = next(r for r in dispatches if r["slot"] == "12")
    assert stem["nominal_flop"] == stem_forward["nominal_flop"]
    codegen = json.loads((HERE / "dispatch16-im2col-codegen.json").read_text(encoding="utf-8"))["dispatches"]
    narrow, aligned = codegen["192"], codegen["164"]
    pack = sum(int(r["median_ns"]) for r in dispatches if "im2col pack" in r["operation"]) / 1e6
    fold = sum(int(r["median_ns"]) for r in dispatches if "col2im fold" in r["operation"]) / 1e6
    gpu = sum(int(r["median_ns"]) for r in dispatches) / 1e6
    phase_ms = {role: sum(int(r["median_ns"]) for r in dispatches if r["stage"] == role) / 1e6
                for role in ("Forward", "dX", "dW")}
    status = "within" if 80 <= measured <= 170 else ("below" if measured < 80 else "above")

    p = HERE / "IM2COL.md"
    with p.open("w", encoding="utf-8") as f:
        f.write(f"""# ResNet-8 im2col comparison on the vivo Y36m

The optional ResNet-8 path lowers each spatial 3×3 convolution to SAME padding, nine ordinary or strided slices, concatenation, reshape and a matrix multiply. The projections keep their 1×1 matrix multiplies. The FP32 training exports for all three batch sizes contain zero `stablehlo.convolution` operations. Mali used the installed bundle and its default compiler directly. [Batch 2 StableHLO](im2col-b2-stablehlo.mlir) · [Batch 8 StableHLO](im2col-b8-stablehlo.mlir) · [Batch 16 StableHLO](dispatch16-im2col-stablehlo.mlir)

## Uninstrumented throughput

Each configuration ran three times. Each batch size used one fixed update count, the same initialization and the same CIFAR-10 sample sequence across devices, implementations and repeats. The order rotates across repeats and batch sizes. One warm-up update was discarded. Timed windows ranged from **{fastest:.2f} to {longest:.2f} s**. The runner waited at least {manifest['cooldown_s']} s, and required thermal status 0 and CPU/GPU HAL readings at or below {manifest['max_start_c']} °C before each launch. Observed launch readings ranged from {min(start):.1f} to {max(start):.1f} °C and post-exit readings from {min(end):.1f} to {max(end):.1f} °C. The battery snapshot records the USB power state. Compilation, warm-up, validation and checkpoint readback are outside the timed window. [Raw trials, temperatures, fingerprints and loss curves](im2col-round2-results.json)

| Batch | Updates | CPU native, images/s | CPU im2col, images/s | Mali im2col, images/s | CPU baseline | Mali/CPU |
|---:|---:|---:|---:|---:|---|---:|
""")
        for b in cases:
            rates = b["median_images_per_s"]
            fastest_cpu = max(CASES[:2], key=rates.__getitem__)
            ratio = f"{rates['mali-im2col']/rates[fastest_cpu]:.3f}×"
            f.write(f"| {b['batch']} | {b['steps']} | " + " | ".join(f"{rates[k]:.2f}" for k in CASES) +
                    f" | {fastest_cpu} | {ratio} |\n")
        f.write(f"""
The throughput columns use the median over three repeats. The CPU baseline is the faster measured implementation for each batch. These are timing ratios. Numerical agreement over the full training horizon is reported separately below.

## Cross-algorithm comparison against CPU native convolution

The original CIFAR-10 budget used 24 updates. With the original tolerances and CPU-native FP32 parameters as reference, **{short_pass}/{len(short)}** CPU and Mali im2col comparisons passed. The maximum loss error was **{short_loss:.4g}** and the maximum final parameter relative L2 error was **{short_weights:.4g}**. [24-update numerical check](im2col-check24.json)

The longer windows report the first loss departure from the original tolerance and final validation metrics. The raw data retains the two sums of squares for relative L2.

| Batch | Implementation | First departure | Validation loss range | Validation accuracy range |
|---:|---|---:|---:|---:|
""")
        for b in cases:
            by_label = {r["label"]: r for r in b["trials"]}
            for implementation in CASES[1:]:
                runs = [r for r in b["trials"] if r["case"] == implementation]
                violations = []
                for r in runs:
                    ref = by_label[r["quality_vs_cpu_native"]["reference"]]
                    for step, (got, expected) in enumerate(zip(r["training_loss"], ref["training_loss"], strict=True), 1):
                        if abs(got - expected) > manifest["loss_atol"] + manifest["loss_rtol"] * abs(expected):
                            violations.append(step)
                            break
                losses = [r["validation"]["loss"] for r in runs]
                accuracy = [r["validation"]["accuracy"] for r in runs]
                first = min(violations, default="?")
                f.write(f"| {b['batch']} | {implementation} | {first} | "
                        f"{min(losses):.5f}?{max(losses):.5f} | {min(accuracy):.2%}?{max(accuracy):.2%} |\n")
        same_path = HERE / "pad4/im2col-round2-same-algorithm.json"
        if same_path.exists():
            pairs = json.loads(same_path.read_text(encoding="utf-8"))
            f.write("\n## Same-algorithm comparison against CPU im2col\n\n"
                    "| Batch | Updates | Maximum loss difference | Maximum final weight relative L2 | First departure |\n"
                    "|---:|---:|---:|---:|---:|\n")
            for b in cases:
                rows = [r for r in pairs if r["batch"] == b["batch"]]
                first = min((r["first_loss_violation_update"] for r in rows if r["first_loss_violation_update"]), default="?")
                f.write(f"| {b['batch']} | {b['steps']} | {max(r['max_absolute_loss_error'] for r in rows):.4g} | "
                        f"{max(r['relative_l2'] for r in rows):.4g} | {first} |\n")
            f.write("\nBatch-2 CPU and Mali im2col departed from native convolution at nearly the same update, "
                    "and the two im2col runs departed from each other later. The timings are consistent with "
                    "long-horizon, small-batch sensitivity to FP32 evaluation order. "
                    "[Matched pairs and squared norms](pad4/im2col-round2-same-algorithm.json)\n")
        f.write(f"""

## Batch 16 prediction and measured bottleneck

Mali im2col measured **{measured:.2f} images/s**, {status} the predicted 80–170 range and **{100*measured/150:.1f}%** of the predicted 150 images/s. The earlier ordinary-convolution FP32 run measured **{comparison:.2f} images/s** over 24 updates. The new im2col median is **{measured/comparison:.2f}×** that measurement, with the longer timing budget above. [Earlier measurements](investigation-results.json)

The separate instrumented run sums to **{gpu:.2f} ms** across dispatch medians. The stem weight gradient, `16 × 27 × 16384`, alone takes **{int(stem['median_ns'])/1e6:.2f} ms ({float(stem['gpu_percent']):.2f}%)** across **{int(stem['dw_output_elements']):,} output values**. Sustaining 150 images/s would allow **{16*1000/150:.2f} ms** for the whole update. The measured stem gradient alone consumes more time than that budget. The forward patch packing and dX slice-adjoint folding total **{pack:.2f} ms** and **{fold:.2f} ms** respectively. Those dispatches account for part of the cost, with the narrow stem gradient dominating the measured gap. Its output width is 27 and its reduction length is 16,384. [Full dispatch distribution](dispatch16-im2col.md) · [Unrounded CSV](dispatch16-im2col.csv)

The stem forward matmul `16384 × 16 × 27` has the same **{int(stem['nominal_flop']):,} nominal FLOP** and takes **{int(stem_forward['median_ns'])/1e6:.3f} ms**. It has 262,144 independent output values with 27 terms per output. The stem dW count shows how the same arithmetic budget maps to a small output and a long reduction. [Im2col Flow IR](dispatch16-im2col-flow.mlir)

The compiler configuration dump shows that the stem dW uses `{narrow['pipeline']}` with workgroup `{narrow['workgroup_size']}` and tile sizes `{narrow['tile_sizes']}`. The neighboring aligned `16 × 144 × 16384` dW uses `{aligned['pipeline']}` with workgroup `{aligned['workgroup_size']}` and tile sizes `{aligned['tile_sizes']}`. Only the aligned configuration specifies a K-reduction tile. The configuration difference is directly observed. Isolating the cost of width, tiling and memory behavior would require a separate controlled measurement. [Compiler configuration excerpts](dispatch16-im2col-codegen.json)

The im2col forward and dX phases, including packing and folding, take **{phase_ms['Forward']:.2f} ms** and **{phase_ms['dX']:.2f} ms**. The earlier ordinary-convolution run spent about **80 ms** and **133 ms** on the corresponding convolution kernels alone. In the im2col trace the slice adjoints lower to shader copies and an elementwise sum. The dW phase is now **{phase_ms['dW']:.2f} ms**, so the measured gains in forward and dX are partly offset by the weight-gradient path. [Ordinary convolution profile](dispatch16.md) · [Im2col Flow IR](dispatch16-im2col-flow.mlir)
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, help="Archive the completed campaign before rendering")
    args = parser.parse_args()
    if args.scratch is not None:
        archive(args.scratch)
    render()
