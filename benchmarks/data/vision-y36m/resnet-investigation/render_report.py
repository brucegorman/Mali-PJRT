import json
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parent
d = json.loads((base / "investigation-results.json").read_text())
profiles = d["profile_medians_and_raw_steps"]
rows = d["unprofiled_24_updates"]
head = """# ResNet-8 investigation on the vivo Y36m

These local experiments isolate the FP32 ResNet-8 compiler fallback. The repository and installed PJRT code remain at their prior revisions. The temporary source, raw logs, inputs, and reports are in this directory.

## Original split path

The profiler assigns a Vulkan timestamp pair to each dispatch. The results below are medians from three synchronized updates after one warm-up. Classifications use each convolution's dispatch name, output shape, and position in the JAX StableHLO graph. The graph has seven forward convolutions, seven weight-gradient convolutions, and six input-gradient convolutions. Some identically shaped operators reuse a kernel name.

| Batch | Wall ms/update | GPU intervals ms/update | Forward conv | Input-gradient conv | Weight-gradient conv | Shader copy kernels |
|---:|---:|---:|---:|---:|---:|---:|
"""
parts = [head]
for b, row in profiles["split"].items():
    m = row["median"]
    g = m["groups"]
    nums = [m["wall_ns"], m["compute_ns"], g["fwd_conv"], g["input_grad_conv"],
            g["weight_grad_conv"], g["shader_memory_ops"]]
    parts.append("| " + " | ".join([b] + [f"{v / 1e6:.2f}" for v in nums]) + " |\n")
share = d["split_dW_share_of_increased_gpu_time_per_image"]
parts.append(f"""
The original path runs 120 dispatches per step with no explicit Vulkan buffer copy in the timed step. At batch 16 the input-gradient convolutions account for 1.67 seconds of GPU time. From batch 2 to 16 the weight-gradient convolutions rise from 25.17 to 47.81 ms per image, accounting for {share:.0%} of the increase in GPU time per image. The shader copy kernels total about 0.5% of the batch-16 GPU intervals. The measurements attribute cost to operations and do not identify a hardware cache or bandwidth limit.

## Explicit ungrouped import

An experimental compiler shim sends the freshly exported ResNet-8 StableHLO graph through an input rewrite before calling the same on-phone IREE compiler and Vulkan target. It translates static ungrouped FP32 convolutions to named Linalg convolutions with explicit two-element stride and dilation vectors. Noncanonical dimension numbers are made explicit with transposes. The input is padded or dilated as specified by each operation. This laboratory path handles the 20 convolutions in this training graph, including the gradients, and the seven convolutions in its validation graph. The unmodified PJRT worker runs the 24-update timing.

The CPU FP32 and ungrouped Mali FP32 trials use the same initial state, sample order, and validation split as the CIFAR-10 study. Each was compiled on the phone and warmed up once. The throughput columns are images/s. The split Mali column reproduces the previous 24-update measurements. The CPU and ungrouped Mali columns are fresh measurements.

| Batch | Split Mali | Ungrouped Mali | Fresh CPU FP32 | Ungrouped/split | Ungrouped/CPU |
|---:|---:|---:|---:|---:|---:|
""")
for r in rows:
    keys = ["prior_split_mali", "native_mali", "cpu_fp32"]
    parts.append("| " + " | ".join([str(r["batch"])] + [f"{r[k]['examples_per_s']:.2f}" for k in keys] +
                 [f"{r['native_over_prior_split_throughput']:.2f}×",
                  f"{r['native_mali_over_fresh_cpu_fp32_throughput']:.3f}×"]) + " |\n")
loss_error = max(r["quality"]["max_abs_loss_error"] for r in rows)
weights_error = max(r["quality"]["relative_l2"] for r in rows)
parts.append(f"""
The ungrouped graph has 78 dispatches per profiled step. The CPU FP32 and ungrouped Mali trajectories pass the original tolerances. Across the 24-step runs the maximum absolute loss difference is {loss_error:.4g} and the largest final weight relative L2 difference is {weights_error:.4g}.

## Isolated layer gradients

These checks run each derivative with resident operands and compare the outputs with the native CPU derivative. The input-gradient case is a stride-2 transition from 16 to 32 channels at 32×32 input resolution. The weight-gradient case is a stride-1 16-channel layer at the same resolution.

| Batch | Gradient | Split ms/call | Ungrouped ms/call | Split/ungrouped |
|---:|---|---:|---:|---:|
""")
for r in d["layer_gradient_isolation"]:
    a,b = (median(r["cases"][case]["wall_ms"]) for case in ("split","native"))
    parts.append(f"| {r['batch']} | {r['gradient']} | {a:.2f} | {b:.2f} | {a/b:.2f}× |\n")
parts.append("""
[Raw intervals and trial results](investigation-results.json) · [Temporary convolution import](explicit_conv.py) · [Profile worker build](build_trace.py) · [Reproduction runner](run_long.py)
""")
(base / "REPORT.md").write_text("".join(parts), encoding="utf-8")
