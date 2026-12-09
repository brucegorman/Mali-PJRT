import collections
import json
from pathlib import Path
import re
from statistics import median

folder = Path(__file__).resolve().parent

def read(p):
    data = p.read_bytes()
    return data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8")

def load(p):
    active = None
    runs = []
    for line in read(p).splitlines():
        words = line.split()
        if line.startswith("RESNET_BEGIN "):
            assert active is None
            active = {"step": int(words[1]), "kernels": collections.defaultdict(list), "samples": []}
        if active is None:
            continue
        if line.startswith("RESNET_KERNEL "):
            active["kernels"][words[1]].append(int(words[2]))
        elif line.startswith("MALI_TIMESTAMPS "):
            active["samples"].append(list(map(int, words[1:])))
        elif line.startswith("MALI_TIMESTAMPS_ERROR "):
            raise RuntimeError(line)
        elif line.startswith("RESNET_END "):
            assert active["step"] == int(words[1])
            active["wall_ns"] = int(words[2])
            perf = tuple(map(sum, zip(*active["samples"], strict=True)))
            active["dispatches"], active["copies"], active["copy_bytes"], active["compute_ns"], active["copy_ns"] = perf
            assert sum(map(len, active["kernels"].values())) == active["dispatches"]
            assert abs(sum(map(sum, active["kernels"].values())) - active["compute_ns"]) <= active["dispatches"]
            runs.append(active)
            active = None
    return runs

def classify(name):
    match = re.fullmatch(r"main_dispatch_(\d+)_conv_([\dx]+)_f32", name)
    if match:
        ordinal, dims = match.groups()
        if int(ordinal) <= 36:
            return "fwd_conv"
        if dims.split("x")[2:4] == ["3", "3"]:
            return "weight_grad_conv"
        return "input_grad_conv"
    if "slow_memcpy" in name:
        return "shader_memory_ops"
    return "other_kernels"

report = {}
for b in (2, 8, 16):
    rows = load(folder / f"trace-b{b}.log")
    for r in rows:
        grouped = collections.Counter()
        for name, intervals in r["kernels"].items():
            grouped[classify(name)] += sum(intervals)
        r["classified_gpu_ns"] = grouped
        r["wall_outside_intervals_ns"] = r["wall_ns"] - r["compute_ns"] - r["copy_ns"]
    assert len(rows) == 3
    groups = rows[0]["classified_gpu_ns"]
    stats = {k: median(r[k] for r in rows) for k in
             ("wall_ns","dispatches","copies","copy_bytes","compute_ns","copy_ns","wall_outside_intervals_ns")}
    stats["groups"] = {k: median(r["classified_gpu_ns"][k] for r in rows) for k in groups}
    kernels = {k: median(sum(r["kernels"][k]) for r in rows) for k in rows[0]["kernels"]}
    report[str(b)] = {"median": stats, "steps": rows, "median_kernel_ns": kernels}
    print(b, round(stats["wall_ns"]/1e6,2), round(stats["compute_ns"]/1e6,2),
          round(stats["wall_outside_intervals_ns"]/1e6,2), stats["dispatches"], stats["copies"],
          {k: round(v/1e6,2) for k,v in stats["groups"].items()})
    print("top",[(name, round(v / 1e6, 2)) for name,v in sorted(kernels.items(),key=lambda row:-row[1])[:6]])
a, b = (report[k]["median"] for k in ("2","16"))
print("per-image incremental ms", {k: round((b["groups"][k]/16 - a["groups"][k]/2)/1e6,3) for k in a["groups"]})
(folder / "split-profile-report.json").write_text(json.dumps(report, indent=2) + "\n")
