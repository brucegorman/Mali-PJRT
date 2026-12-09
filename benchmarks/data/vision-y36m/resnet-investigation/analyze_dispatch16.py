"""Convert the batch-16 timestamp capture to raw JSON and rebuild its dispatch table."""

import argparse
import csv
import json
from math import prod
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
RAW = HERE / "dispatch16-timestamps.json"
FLOW = HERE / "resnet-b16-explanation-flow.mlir"
HLO = HERE / "resnet-b16-ungrouped-stablehlo.mlir"


def read_capture(path):
    data = path.read_bytes()
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8")


def conditions(directory, boundary):
    thermal = read_capture(directory / f"dispatch16-thermal-{boundary}.txt")
    battery = read_capture(directory / f"dispatch16-battery-{boundary}.txt")
    _, _, current = thermal.partition("Current temperatures from HAL:")
    return {
        "thermal_status": int(re.search(r"Thermal Status:\s*(\d+)", thermal)[1]),
        "hal_celsius": {name: float(value) for value, name in re.findall(
            r"Temperature\{mValue=([-\d.]+), mType=\d+, mName=(\w+),", current)},
        "battery_fields": {k.strip(): v.strip() for k, v in re.findall(
            r"^\s*(AC powered|USB powered|Wireless powered|status|level|temperature):\s*([^\r\n]+)",
            battery, re.M)},
    }


def capture(directory, raw_path=RAW, variant="explicit ungrouped import"):
    lines = read_capture(directory / "dispatch16-measurement.txt").splitlines()
    steps = []
    active = None
    warmup = []
    launch = None
    for line in lines:
        if line.startswith("RESNET_BEGIN "):
            if active is not None:
                raise ValueError("Overlapping update markers")
            active = {"update": int(line.split()[1]), "dispatches": [], "command_buffers": []}
        elif line.startswith("VISION_RESULT "):
            launch = json.loads(line.removeprefix("VISION_RESULT "))
        elif active is not None:
            if line.startswith("RESNET_KERNEL "):
                _, name, elapsed = line.split()
                active["dispatches"].append([name, int(elapsed)])
            elif line.startswith("MALI_TIMESTAMPS "):
                active["command_buffers"].append(list(map(int, line.split()[1:])))
            elif line.startswith("MALI_TIMESTAMPS_ERROR "):
                raise ValueError(line)
            elif line.startswith("RESNET_END "):
                _, update, wall = line.split()
                if int(update) != active["update"]:
                    raise ValueError("Mismatched update markers")
                active["wall_ns"] = int(wall)
                steps.append(active)
                active = None
        elif not steps and line.startswith("RESNET_KERNEL "):
            _, name, elapsed = line.split()
            warmup.append([name, int(elapsed)])
    if active is not None or not launch or len(steps) != launch["steps"]:
        raise ValueError("Incomplete run")
    digests = read_capture(directory / "dispatch16-fingerprints.txt").splitlines()
    data = {
        "spec": {"phone": "vivo Y36m", "gpu": "Mali-G57 MC2", "compiler": "IREE 3.11.0 / e4a3b040",
                 "variant": variant, "temperature_scope": "before launcher and after exit",
                 "command_buffer_fields": ["dispatch_count", "explicit_copy_count", "explicit_copy_bytes",
                                           "compute_ns", "explicit_copy_ns"]},
        "conditions": {b: conditions(directory, b) for b in ("before", "after")},
        "phone_file_sha256": {Path(path).name: sha for sha, path in (line.split() for line in digests)},
        "launch_result": launch, "warmup_dispatches": warmup, "steps": steps,
    }
    raw_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def convolution_facts():
    dims = r"dim_numbers = \[([^]]+)\]x\[([^]]+)\]->\[([^]]+)\]"
    result = []
    for line in HLO.read_text(encoding="utf-8").splitlines():
        if "stablehlo.convolution(" not in line:
            continue
        assert "batch_group_count = 1 : i64, feature_group_count = 1 : i64" in line
        lhs_dim, rhs_dim, out_dim = [x.split(", ") for x in re.search(dims, line).groups()]
        operand_types = line.split(" : (")[1]
        lhs, rhs, out = [tuple(map(int, m.split("x"))) for m in re.findall(r"tensor<([\dx]+)xf32>", operand_types)]
        stride = pair(line, "stride")
        lhs_step = pair(line, "lhs_dilate")
        rhs_step = pair(line, "rhs_dilate")
        padding = re.search(r"pad = \[\[(-?\d+), (-?\d+)\], \[(-?\d+), (-?\d+)\]\]", line)
        low = (int(padding[1]), int(padding[3]))
        valid = []
        kernel = []
        for i, axis in enumerate(("0", "1")):
            n_in = lhs[lhs_dim.index(axis)]
            n_out = out[out_dim.index(axis)]
            n_kernel = rhs[rhs_dim.index(axis)]
            kernel.append(n_kernel)
            positions = (o * stride[i] + k * rhs_step[i] - low[i]
                         for o in range(n_out) for k in range(n_kernel))
            valid.append(sum(0 <= pos <= (n_in - 1) * lhs_step[i] and pos % lhs_step[i] == 0
                             for pos in positions))
        channels = rhs[rhs_dim.index("i")]
        reduction = prod(kernel) * channels
        effective = 2 * prod(valid) * channels * out[out_dim.index("b")] * out[out_dim.index("f")]
        stage = "dW" if lhs_dim[0] == "f" else ("dX" if rhs_dim.index("i") > rhs_dim.index("o") else "Forward")
        result.append({"stage": stage, "effective_flop": effective, "nominal_flop": 2 * prod(out) * reduction,
                       "output_elements": prod(out), "reduction": reduction, "lhs_dilate": lhs_step,
                       "stablehlo_result": line.strip().split()[0]})
    assert len(result) == 20
    return result


def pair(line, key):
    return tuple(map(int, re.search(rf"\b{key} = \[(\d+), (\d+)\]", line).groups()))


def get_rows(raw):
    steps = raw["steps"]
    flow_names = re.findall(r"\bflow\.dispatch @\w+::@(\w+)\(", FLOW.read_text(encoding="utf-8"))
    assert len(flow_names) == 78 and len(steps) >= 3
    assert [name for name, _ in raw["warmup_dispatches"]] == flow_names
    for index, step in enumerate(steps, 1):
        assert step["update"] == index and [name for name, _ in step["dispatches"]] == flow_names
        n, copies, size, compute, copy_ns = map(sum, zip(*step["command_buffers"], strict=True))
        assert n == len(flow_names) and copies == size == copy_ns == 0
        assert abs(sum(elapsed for _, elapsed in step["dispatches"]) - compute) <= n

    conv = iter(convolution_facts())
    rows = []
    for i, name in enumerate(flow_names):
        ordinal, operation = re.fullmatch(r"main_dispatch_(\d+)_(.+)", name).groups()
        elapsed = median(step["dispatches"][i][1] for step in steps)
        row = {"slot": i + 1, "dispatch": name, "median_ns": elapsed}
        if operation.startswith("conv_"):
            facts = next(conv)
            shape = tuple(map(int, re.fullmatch(r"conv_([\dx]+)_f32", operation)[1].split("x")))
            assert prod(shape[:4]) == facts["output_elements"] and prod(shape[4:]) == facts["reduction"]
            row.update(facts, operation="convolution")
        elif operation.startswith("matmul_"):
            m, n, k = map(int, re.fullmatch(r"matmul_(\d+)x(\d+)x(\d+)_f32", operation).groups())
            stage = ({"34": "dW", "50": "dW", "64": "dW", "35": "dX", "46": "dX", "60": "dX"}
                     .get(ordinal, "Forward"))
            row.update(stage=stage, operation="matmul", nominal_flop=2 * m * n * k, effective_flop=2 * m * n * k,
                       output_elements=m * n, reduction=k)
        else:
            family = next((kind for prefix, kind in (("slow_memcpy", "shader copy"), ("transpose", "transpose"),
                          ("reduction", "reduction"), ("matvec_like", "loss dot/reduction"),
                          ("elementwise", "elementwise")) if operation.startswith(prefix)), operation)
            row.update(stage="Other", operation=family)
        rows.append(row)
    assert next(conv, None) is None
    return sorted(rows, key=lambda row: (-row["median_ns"], row["slot"]))


def render(raw, rows):
    total = sum(r["median_ns"] for r in rows)
    wall = median(s["wall_ns"] for s in raw["steps"])
    gpu_step = median(sum(cb[3] for cb in s["command_buffers"]) for s in raw["steps"])
    fwd = [r for r in rows if r["stage"] == "Forward" and r["operation"] == "convolution"]
    dx = [r for r in rows if r["stage"] == "dX" and r["operation"] == "convolution"]
    dw = [r for r in rows if r["stage"] == "dW" and r["operation"] == "convolution"]
    dx_ns = sum(r["median_ns"] for r in dx)
    dw_ns = sum(r["median_ns"] for r in dw)
    fwd_rate = sum(r["effective_flop"] for r in fwd) / sum(r["median_ns"] for r in fwd)
    dx_pred = sum(r["median_ns"] * r["effective_flop"] / r["nominal_flop"] for r in dx)
    dw_pred = sum(r["effective_flop"] for r in dw) / fwd_rate
    delta = dx_ns + dw_ns - dx_pred - dw_pred
    stride2 = sum(r["median_ns"] for r in dx if r["lhs_dilate"] == (2, 2))
    top = sum(r["median_ns"] for r in rows[:5])
    cond = raw["conditions"]
    before, after = (cond[b]["hal_celsius"] for b in ("before", "after"))
    bat = [cond[b]["battery_fields"] for b in ("before", "after")]

    path = HERE / "dispatch16.md"
    with path.open("w", encoding="utf-8") as fo, (HERE / "dispatch16.csv").open("w", encoding="utf-8", newline="") as co:
        fo.write(f"""# ResNet-8 batch 16 dispatch distribution

FP32 explicit ungrouped import on the vivo Y36m, compiled on the phone. One discarded warm-up and {len(raw['steps'])} synchronized measured updates. The trace has {len(rows)} dispatch occurrences per update. The HAL CPU/GPU readings before launch were {before['CPU']:.3f}/{before['GPU']:.3f} °C and after exit were {after['CPU']:.3f}/{after['GPU']:.3f} °C. Android thermal status was {cond['before']['thermal_status']} before and {cond['after']['thermal_status']} after. USB power was reported as {bat[0]['USB powered']}/{bat[1]['USB powered']}, with battery level {bat[0]['level']}/{bat[1]['level']}% and temperature {int(bat[0]['temperature'])/10:.1f}/{int(bat[1]['temperature'])/10:.1f} °C. These are run-boundary snapshots, outside individual timed updates.

`Slot` is one-based execution order. Repeated names have separate slots. Calls are sorted by their per-slot median over updates. Fractions divide by the sum of all slot medians ({total/1e6:.3f} ms). The independent median of per-update GPU timestamp totals is {gpu_step/1e6:.3f} ms, and median synchronized wall time is {wall/1e6:.3f} ms. Explicit Vulkan buffer-copy count was zero in each measured step. Shader copies appear in the table.

Nominal FLOP counts two FLOPs per MAC in the convolution or matrix-multiply iteration domain. It includes the padded and inserted zeros represented by the compiler IR. Effective FLOP excludes structurally zero input terms using the StableHLO stride, padding and dilation. It retains data-dependent zeros. For dW, the reduction column gives the nominal terms per output, which can vary after padding is removed. Fused epilogues and standalone non-contractions are outside the FLOP count. These are IR work counts. Issued shader instructions and hardware FLOPs were outside the measurement scope.

| Rank | Slot | Dispatch name | Role and operation | ms | GPU % | Cumulative % | Nominal FLOP | Effective FLOP | Nominal GFLOP/s | Effective GFLOP/s | dW output elements | dW reduction length |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
""")
        writer = csv.writer(co)
        writer.writerow(("rank", "slot", "dispatch", "stage", "operation", "median_ns", "gpu_percent",
                         "cumulative_gpu_percent", "nominal_flop", "effective_flop", "nominal_gflops",
                         "effective_gflops", "dw_output_elements", "dw_reduction_length", "stablehlo_result"))
        cumulative = 0
        for rank, r in enumerate(rows, 1):
            ns = r["median_ns"]
            cumulative += ns
            percentage, cumulative_percentage = 100 * ns / total, 100 * cumulative / total
            nominal, effective = r.get("nominal_flop"), r.get("effective_flop")
            rates = (nominal / ns, effective / ns) if nominal and ns else (None, None)
            elements, reduction = (r["output_elements"], r["reduction"]) if r["stage"] == "dW" else (None, None)
            writer.writerow((rank, r["slot"], r["dispatch"], r["stage"], r["operation"], ns, percentage,
                             cumulative_percentage, nominal, effective, *rates, elements, reduction,
                             r.get("stablehlo_result")))
            metrics = [f"{v:,}" if v is not None else "—" for v in (nominal, effective)]
            metrics.extend(f"{v:.3f}" if v is not None else "—" for v in rates)
            metrics.extend(f"{v:,}" if v is not None else "—" for v in (elements, reduction))
            fo.write(f"| {rank} | {r['slot']} | `{r['dispatch']}` | {r['stage']} / {r['operation']} | "
                     f"{ns/1e6:.3f} | {percentage:.3f} | {cumulative_percentage:.3f} | " + " | ".join(metrics) + " |\n")
        fwd_ns = sum(r["median_ns"] for r in fwd)
        other = total - dx_ns - dw_ns - fwd_ns
        fo.write(f"""
## Answers

1. The five largest dispatches occupy **{100*top/total:.2f}%** of total slot medians ({top/1e6:.3f} ms). The two calls to the same dW shader are separate dispatches.
2. Forward convolution occupies **{fwd_ns/1e6:.3f} ms ({100*fwd_ns/total:.2f}%)**, at **{fwd_rate:.3f} effective GFLOP/s**. That is about **6%** of the same phone's measured 75.41 GFLOP/s standalone mixed-precision GEMM. The GEMM uses FP16 operands and a much larger shape, so the ratio provides context across workloads and precisions. Low throughput in the generated convolution code is already a major contributor in the forward pass. The wasted dX arithmetic and long dW reductions add training-specific costs. Convolution dX with structural zeros occupies **{dx_ns/1e6:.3f} ms ({100*dx_ns/total:.2f}%)**, including the two stride-2 dispatches at **{stride2/1e6:.3f} ms ({100*stride2/total:.2f}%)**. Long-reduction convolution dW occupies **{dw_ns/1e6:.3f} ms ({100*dw_ns/total:.2f}%)**. Other dispatches occupy **{other/1e6:.3f} ms ({100*other/total:.2f}%)**, including the projection/head matrix multiplies. These shares cover the whole affected dispatches. [Standalone GEMM baseline](../../../OPTIMIZATION_LOG.md)
3. **Prediction.** Assume each convolution dX retains its measured nominal FLOP rate while eliminating the structurally zero arithmetic. Its modeled time is `sum(dX_ms × effective_FLOP / nominal_FLOP)` = **{dx_pred/1e6:.3f} ms**. The seven forward convolutions deliver `sum(effective_FLOP) / sum(ms)` = **{fwd_rate:.3f} GFLOP/s** after unit conversion. At that effective rate, the seven convolution dW dispatches take `sum(dW_effective_FLOP) / forward_rate` = **{dw_pred/1e6:.3f} ms**. Adding forward convolution and the remaining dispatches (**{(fwd_ns+other)/1e6:.3f} ms**) gives **{(total-delta)/1e6:.3f} ms** of modeled dispatch time, down from **{total/1e6:.3f} ms**. Applying the same **{delta/1e6:.3f} ms** saving to the measured wall median predicts **{wall/1e6:.3f} → {(wall-delta)/1e6:.3f} ms/update**. This is a lower-end estimate of attainable speedup under the model because it leaves the slow forward path fixed and sets the dW target to that same forward rate. The estimate assumes linear scaling of dX time with arithmetic and fixed projection/head matmuls, copy kernels, and time outside dispatch intervals.

[Raw timestamps, device conditions and fingerprints](dispatch16-timestamps.json) · [Flow IR and execution order](resnet-b16-explanation-flow.mlir) · [StableHLO dimensions](resnet-b16-ungrouped-stablehlo.mlir) · [Calculation and validation](analyze_dispatch16.py) · [Full-precision CSV](dispatch16.csv)
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, help="Import fresh temporary ADB captures before rendering")
    args = parser.parse_args()
    if args.capture_dir is not None:
        capture(args.capture_dir)
    data = json.loads(RAW.read_text(encoding="utf-8"))
    render(data, get_rows(data))
