"""Rebuild the im2col dispatch distribution from Vulkan timestamps and compiler IR."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import median

from analyze_dispatch16 import HERE, capture, convolution_facts


RAW = HERE / "dispatch16-im2col.json"
PAD4 = HERE / "pad4"
SPATIAL_DOTS = (12, 24, 36, 48, 60, 73, 85, 101, 102, 115, 116, 133, 134, 147, 148, 165, 166, 179, 180, 193)
FORWARD_PACK = ((2, 11), (14, 23), (26, 35), (38, 47), (50, 59), (63, 72), (75, 84))
DX_FOLD = ((103, 113), (117, 127), (135, 145), (149, 159), (167, 177), (181, 191))
DW_SLOTS = {98, 101, 115, 128, 129, 133, 147, 160, 161, 165, 179, 193}


def rows_for(raw, *, stem_pad4=False):
    stem = "dispatch16-im2col-pad4" if stem_pad4 else "dispatch16-im2col"
    directory = PAD4 if stem_pad4 else HERE
    hlo = (directory / f"{stem}-stablehlo.mlir").read_text(encoding="utf-8")
    assert "stablehlo.convolution" not in hlo and hlo.count("stablehlo.dot_general") == 29
    if stem_pad4:
        flow_names = json.loads((directory / "flow-dispatch-order.json").read_text(encoding="utf-8"))["dispatches"]
    else:
        flow_names = re.findall(r"\bflow\.dispatch @\w+::@(\w+)\(", (directory / f"{stem}-flow.mlir").read_text(encoding="utf-8"))
    assert len(flow_names) == 194 and len(raw["steps"]) >= 3
    assert [name for name, _ in raw["warmup_dispatches"]] == flow_names
    assert raw["launch_result"]["standard_conv"] == ("im2col-pad4" if stem_pad4 else "im2col")
    for step in raw["steps"]:
        assert [name for name, _ in step["dispatches"]] == flow_names
        n, copies, size, compute, copy_ns = map(sum, zip(*step["command_buffers"], strict=True))
        assert n == len(flow_names) and copies == size == copy_ns == 0
        assert abs(sum(ns for _, ns in step["dispatches"]) - compute) <= n

    convolution = dict(zip(SPATIAL_DOTS, convolution_facts(), strict=True))
    rows = []
    for slot, name in enumerate(flow_names, 1):
        if slot <= 88:
            stage = "Forward"
        elif slot in DW_SLOTS:
            stage = "dW"
        elif 99 <= slot <= 192:
            stage = "dX"
        else:
            stage = "Other"
        kind = next((kind for tag, kind in (("slow_memcpy", "shader copy"), ("elementwise", "elementwise"),
                     ("transpose", "transpose"), ("matvec_like", "loss dot/reduction"), ("reduction", "reduction"))
                     if tag in name), None)
        row = {"slot": slot, "dispatch": name, "stage": stage, "kind": kind,
               "median_ns": median(step["dispatches"][slot - 1][1] for step in raw["steps"])}
        if any(start <= slot <= end for start, end in FORWARD_PACK):
            row["kind"] += " / im2col pack"
        if any(start <= slot <= end for start, end in DX_FOLD):
            row["kind"] += " / col2im fold"
        matmul = re.search(r"_matmul_(\d+)x(\d+)x(\d+)_f32$", name)
        if matmul:
            m, n, k = map(int, matmul.groups())
            nominal = 2 * m * n * k
            facts = convolution.get(slot)
            if facts:
                assert stage == facts["stage"] and facts["effective_flop"] <= nominal
                padded_stem_dot = stem_pad4 and slot in (12, 193)
                if stage == "dW":
                    outputs = facts["output_elements"] * 4 // 3 if padded_stem_dot else facts["output_elements"]
                    assert m * n == outputs and k == facts["reduction"]
                if stage != "dX":
                    expected_flop = facts["nominal_flop"] * 4 // 3 if padded_stem_dot else facts["nominal_flop"]
                    assert nominal == expected_flop
            row.update(kind="spatial matmul" if facts else "projection/head matmul",
                       nominal_flop=nominal, effective_flop=facts["effective_flop"] if facts else nominal,
                       dw_outputs=m * n if stage == "dW" else None, dw_reduction=k if stage == "dW" else None,
                       reference_stablehlo_result=facts["stablehlo_result"] if facts else None)
        assert row["kind"], row
        rows.append(row)
    assert sum("nominal_flop" in row for row in rows) == 29
    return sorted(rows, key=lambda row: (-row["median_ns"], row["slot"]))


def render(raw, rows, *, stem_pad4=False):
    total = sum(row["median_ns"] for row in rows)
    wall = median(s["wall_ns"] for s in raw["steps"])
    gpu = median(sum(cb[3] for cb in s["command_buffers"]) for s in raw["steps"])
    top = sum(row["median_ns"] for row in rows[:5])
    stem = next(row for row in rows if row["slot"] == 193)
    pack = sum(r["median_ns"] for r in rows if "im2col pack" in r["kind"])
    fold = sum(r["median_ns"] for r in rows if "col2im fold" in r["kind"])
    stats = {stage: Counter() for stage in ("Forward", "dX", "dW", "Other")}
    cond = raw["conditions"]
    before, after = (cond[b]["hal_celsius"] for b in ("before", "after"))
    battery = [cond[b]["battery_fields"] for b in ("before", "after")]
    cumulative = 0
    prefix = "dispatch16-im2col-pad4" if stem_pad4 else "dispatch16-im2col"
    directory = PAD4 if stem_pad4 else HERE
    flow_link = "flow-dispatch-order.json" if stem_pad4 else f"{prefix}-flow.mlir"
    reference_link = "../resnet-b16-ungrouped-stablehlo.mlir" if stem_pad4 else "resnet-b16-ungrouped-stablehlo.mlir"
    variant = "im2col pad4" if stem_pad4 else "im2col"
    stem_n = 36 if stem_pad4 else 27

    with (directory / f"{prefix}.md").open("w", encoding="utf-8") as md, (
            directory / f"{prefix}.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("rank", "slot", "dispatch", "stage", "operation", "median_ns", "gpu_percent", "cumulative_gpu_percent",
                         "nominal_flop", "effective_flop", "nominal_gflops", "effective_gflops", "dw_output_elements",
                         "dw_reduction_length", "reference_stablehlo_result"))
        md.write(f"""# ResNet-8 {variant} batch 16 dispatch distribution

Vivo Y36m, FP32, on-device IREE compilation with the bundled compiler, one discarded warm-up and {len(raw['steps'])} synchronized updates. Before launch and after exit, respectively, Android HAL CPU/GPU readings were {before['CPU']:.3f}/{before['GPU']:.3f} and {after['CPU']:.3f}/{after['GPU']:.3f} °C. Thermal status was {cond['before']['thermal_status']}/{cond['after']['thermal_status']}, USB power {battery[0]['USB powered']}/{battery[1]['USB powered']} and battery temperature {int(battery[0]['temperature'])/10:.1f}/{int(battery[1]['temperature'])/10:.1f} °C. This is an instrumented diagnostic run with a shorter update budget than the uninstrumented throughput campaign.

Percentages divide by the sum of the {len(rows)} per-slot medians ({total/1e6:.3f} ms). The median per-update GPU total is {gpu/1e6:.3f} ms and the median synchronized wall interval is {wall/1e6:.3f} ms. The GPU totals are sums of recorded intervals, and explicit Vulkan buffer copies numbered zero. Shader copy dispatches are listed individually. The slot ranges for forward packing, backward folding and dW preparation are tied to the saved Flow SSA use order.

FLOPs count two operations per MAC over the matmul iteration domain in Flow. Effective counts for the twenty spatial matmuls exclude structural padding using their matching mathematical convolution in the ungrouped StableHLO reference. Both counts omit epilogues and non-matmul arithmetic. They describe the IR work, with no hardware instruction counter. dW reduction length is the nominal number of terms per output.

| Rank | Slot | Dispatch | Role / operation | ms | GPU % | Cumulative % | Nominal FLOP | Effective FLOP | Nominal GFLOP/s | Effective GFLOP/s | dW outputs | dW reduction |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
""")
        for rank, row in enumerate(rows, 1):
            duration = row["median_ns"]
            cumulative += duration
            n, e = row.get("nominal_flop"), row.get("effective_flop")
            rates = (n / duration, e / duration) if n and duration else (None, None)
            percentage, cum = 100 * duration / total, 100 * cumulative / total
            wout, wred = row.get("dw_outputs"), row.get("dw_reduction")
            writer.writerow((rank, row["slot"], row["dispatch"], row["stage"], row["kind"], duration, percentage, cum,
                             n, e, *rates, wout, wred, row.get("reference_stablehlo_result")))
            formatted = [f"{v:,}" if v is not None else "—" for v in (n, e)]
            formatted += [f"{v:.3f}" if v is not None else "—" for v in rates]
            formatted += [f"{v:,}" if v is not None else "—" for v in (wout, wred)]
            md.write(f"| {rank} | {row['slot']} | `{row['dispatch']}` | {row['stage']} / {row['kind']} | "
                     f"{duration/1e6:.3f} | {percentage:.3f} | {cum:.3f} | " + " | ".join(formatted) + " |\n")
            bucket = stats[row["stage"]]
            bucket["ns"] += duration
            bucket["nominal"] += n or 0
            bucket["effective"] += e or 0
            bucket["matmul_ns"] += duration if n else 0

        md.write("\n## Phase totals\n\n| Role | ms | GPU % | Matmul ms | Nominal GFLOP/s (phase) | Effective GFLOP/s (phase) | Effective GFLOP/s (matmuls only) |\n"
                 "|---|---:|---:|---:|---:|---:|---:|\n")
        stats["All"] = sum(stats.values(), Counter())
        for stage, g in stats.items():
            matmul_rate = f"{g['effective']/g['matmul_ns']:.3f}" if g["matmul_ns"] else "—"
            nominal_rate = f"{g['nominal']/g['ns']:.3f}" if g["nominal"] else "—"
            effective_rate = f"{g['effective']/g['ns']:.3f}" if g["effective"] else "—"
            md.write(f"| {stage} | {g['ns']/1e6:.3f} | {100*g['ns']/total:.2f} | {g['matmul_ns']/1e6:.3f} | "
                     f"{nominal_rate} | {effective_rate} | {matmul_rate} |\n")
        md.write(f"""
The top five slots occupy **{100*top/total:.2f}%** of total slot medians. The stem dW matmul `16 × {stem_n} × 16384` takes **{stem['median_ns']/1e6:.3f} ms ({100*stem['median_ns']/total:.2f}%)** at **{stem['effective_flop']/stem['median_ns']:.3f} effective GFLOP/s**. Its nominal tally is {stem['nominal_flop']:,} FLOP. Forward patch preparation totals **{pack/1e6:.3f} ms**, and the six backward slice-adjoint folding regions total **{fold/1e6:.3f} ms**. Both totals are subsets of the phase rows. GPU occupancy, issued instructions and bytes transferred inside shaders were outside this measurement.

[Raw Vulkan intervals and conditions]({prefix}.json) · [Flow dispatch order]({flow_link}) · [Im2col training StableHLO]({prefix}-stablehlo.mlir) · [Ungrouped mathematical reference]({reference_link}) · [Full-precision CSV]({prefix}.csv)
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--pad4", action="store_true")
    args = parser.parse_args()
    path = PAD4 / "dispatch16-im2col-pad4.json" if args.pad4 else RAW
    if args.capture_dir is not None:
        capture(args.capture_dir, path, "im2col-pad4, bundled compiler without shim" if args.pad4 else
                "im2col, bundled compiler without shim")
    raw = json.loads(path.read_text(encoding="utf-8"))
    render(raw, rows_for(raw, stem_pad4=args.pad4), stem_pad4=args.pad4)
