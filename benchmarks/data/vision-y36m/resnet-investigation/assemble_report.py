from collections import Counter
from pathlib import Path
from statistics import median
import hashlib
import json
import re
import numpy as np

from summarize import load

root = Path(__file__).resolve().parents[2]
base = Path(__file__).resolve().parent
batches = (2, 8, 16)
split = json.loads((base / "split-profile-report.json").read_text())
original_dir = root / "build/vision-cifar10"
iree_revision = "e4a3b0405d7d23554da26403658d0e8c3c5ecf25"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def native_group(name):
    match = re.fullmatch(r"main_dispatch_(\d+)_conv_[\dx]+_f32", name)
    if match:
        ordinal = int(match[1])
        if ordinal <= 22:
            return "fwd_conv"
        if ordinal in (38, 43, 52, 57, 66, 76):
            return "weight_grad_conv"
        assert ordinal in (41, 48, 55, 62, 69, 74)
        return "input_grad_conv"
    return "shader_memory_ops" if "slow_memcpy" in name else "other_kernels"

def median_native(b):
    rows = load(base / f"native-b{b}.log")
    assert len(rows) == 3
    for r in rows:
        categories = Counter()
        for name, values in r["kernels"].items():
            categories[native_group(name)] += sum(values)
        r["classified_gpu_ns"] = categories
        r["wall_outside_intervals_ns"] = r["wall_ns"] - r["compute_ns"] - r["copy_ns"]
    totals = {k: median(r[k] for r in rows) for k in ("wall_ns", "compute_ns", "copy_ns", "dispatches", "copies")}
    totals["groups"] = {k: median(r["classified_gpu_ns"][k] for r in rows) for k in rows[0]["classified_gpu_ns"]}
    return {"median": totals, "steps": rows}

def read_json(path):
    return json.loads(path.read_text())

def quality(gpu, cpu, w_gpu, w_cpu):
    for k in ("batch", "steps", "model", "seed", "training_indices_sha256", "validation_indices_sha256"):
        assert gpu[k] == cpu[k], k
    p, q = (np.load(p).astype(np.float64) for p in (w_gpu, w_cpu))
    loss = np.asarray(gpu["training_loss"]) - np.asarray(cpu["training_loss"])
    difference = float(np.linalg.norm(p - q) / np.linalg.norm(q))
    assert np.allclose(gpu["training_loss"], cpu["training_loss"], rtol=0.003, atol=0.01) and difference <= 0.01
    return {"max_abs_loss_error": float(np.max(np.abs(loss))), "relative_l2": difference,
            "validation_loss_abs_error": abs(gpu["validation"]["loss"] - cpu["validation"]["loss"])}

def main():
    native = {str(b): median_native(b) for b in batches}
    d = {"device": "vivo Y36m (Mali-G57 MC2)", "iree_revision": iree_revision, "precision": "fp32",
         "runtime_source_sha256": {
             "profile_worker": digest(base / "trace-pjrt/mali_worker"),
             "production_worker": digest(root / "build/vision-pjrt/mali_worker"),
             "conv_rewrite": digest(base / "explicit_conv.py"),
         },
         "profile_medians_and_raw_steps": {"split": split, "native": native}, "unprofiled_24_updates": []}
    old, large = (split[str(b)]["median"] for b in (2,16))
    extra = {k: (large["groups"][k]/16-old["groups"][k]/2)/1e6 for k in old["groups"]}
    d["split_gpu_time_increase_ms_per_image_batch2_to16"] = extra
    d["split_dW_share_of_increased_gpu_time_per_image"] = extra["weight_grad_conv"] / (
            (large["compute_ns"]/16-old["compute_ns"]/2) / 1e6)
    for b in batches:
        old = read_json(original_dir / f"resnet-8-b{b}-mali-fp32-r1.json")
        c = read_json(base / f"run24-cpu-b{b}.json")
        g = read_json(base / f"run24-native-b{b}.json")
        q = quality(g, c, base / f"run24-native-b{b}.npy", base / f"run24-cpu-b{b}.npy")
        g["standard_conv"] = "named-ungrouped-linalg via experimental input rewrite"
        d["unprofiled_24_updates"].append({"batch": b, "prior_split_mali": old, "native_mali": g, "cpu_fp32": c,
            "native_over_prior_split_throughput": old["train_s"] / g["train_s"],
            "native_mali_over_fresh_cpu_fp32_throughput": c["train_s"] / g["train_s"], "quality": q})
    gradients = base / "grad-probes.json"
    if gradients.exists():
        d["layer_gradient_isolation"] = read_json(gradients)
    (base / "investigation-results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("delta/image", extra, "dW share", d["split_dW_share_of_increased_gpu_time_per_image"])
    print("native profile breakdown", {b: {k: v/1e6 for k,v in r["median"]["groups"].items()} for b,r in native.items()})
    for row in d["unprofiled_24_updates"]:
        print(row["batch"], [(k, round(row[k]["train_s"],3), round(row[k]["examples_per_s"],2))
                             for k in ("prior_split_mali","native_mali","cpu_fp32")],
              row["native_over_prior_split_throughput"], row["quality"],
              [row[k]["validation"]["correct"] for k in ("native_mali","cpu_fp32")])
    for row in d.get("layer_gradient_isolation", []):
        print(row["batch"], row["gradient"], {k: round(median(v["wall_ms"]),3) for k,v in row["cases"].items()},
              row["split_over_native"])

if __name__ == "__main__":
    main()
