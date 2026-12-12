import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FOLLOWUP = ROOT / "benchmarks/data/vision-y36m/vit-sweep/followup"

for name in ("b64-mixed-base-detail", "b64-mixed-packed-detail"):
    meta = json.loads((FOLLOWUP / f"{name}.json").read_text(encoding="utf-8"))
    print(f"=== {name} ===")
    print("  thermal_before:", meta.get("thermal_before"))
    print("  thermal_after:", meta.get("thermal_after"))
    samples = meta.get("samples", [])
    print("  num samples:", len(samples), "sample wall_ms:", [round(s["wall_ns"]/1e6, 3) for s in samples[:5]])
    print("  sample gpu_sum_ms:", [round(sum(x[1] for x in s["dispatches"])/1e6, 3) for s in samples[:5]])

base_cg = json.loads((FOLLOWUP / "b64-mixed-base-detail-codegen.json").read_text(encoding="utf-8"))["executables"]
pack_cg = json.loads((FOLLOWUP / "b64-mixed-packed-detail-codegen.json").read_text(encoding="utf-8"))["executables"]
base_map = json.loads((FOLLOWUP / "b64-mixed-base-detail-dispatch-map.json").read_text(encoding="utf-8"))
pack_map = json.loads((FOLLOWUP / "b64-mixed-packed-detail-dispatch-map.json").read_text(encoding="utf-8"))

print("\n=== CODEGEN COMPARISON FOR matmul_192x64x4096_f32xf16xf32 ===")
for side, cg, mp in [("BASE", base_cg, base_map), ("PACKED", pack_cg, pack_map)]:
    for k, v in cg.items():
        if "192x64x4096" in k:
            print(side, k, "workgroup:", v["workgroup"], "pipeline:", v["pipeline"])
            print("  metadata:", mp["dispatch_metadata"].get(k))
            for line in v["lowering"]:
                print(" ", line)

print("\n=== BASE order around dW/dX/LayerNorm (slots 95..193) vs PACKED ===")
bo = base_map["timestamp_dispatch_order"]
po = pack_map["timestamp_dispatch_order"]
for i, name in enumerate(bo):
    if any(t in name for t in ("reduction_64x64x64", "transpose_4096x64", "reduction_4096x64", "192x64x4096", "4096x64x192", "transpose_3x64", "128x64x4096", "4096x128x64")):
        print(f"  BASE [{i:3d}] {name}")
print("---")
for i, name in enumerate(po):
    if any(t in name for t in ("reduction_64x64x64", "transpose_4096x64", "transpose_4096x128", "reduction_4096x64", "192x64x4096", "4096x64x192", "transpose_3x64", "128x64x4096", "4096x128x64")):
        print(f"  PACK [{i:3d}] {name}")
