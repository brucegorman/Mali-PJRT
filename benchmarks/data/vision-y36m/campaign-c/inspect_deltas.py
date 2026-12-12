import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FOLLOWUP = ROOT / "benchmarks/data/vision-y36m/vit-sweep/followup"

deltas = json.loads((FOLLOWUP / "layout-deltas.json").read_text(encoding="utf-8"))
base_sum = json.loads((FOLLOWUP / "b64-mixed-base-detail-summary.json").read_text(encoding="utf-8"))
pack_sum = json.loads((FOLLOWUP / "b64-mixed-packed-detail-summary.json").read_text(encoding="utf-8"))
base_map = json.loads((FOLLOWUP / "b64-mixed-base-detail-dispatch-map.json").read_text(encoding="utf-8"))
pack_map = json.loads((FOLLOWUP / "b64-mixed-packed-detail-dispatch-map.json").read_text(encoding="utf-8"))

print(f"Base dispatches: {sum(len(d['base']) for d in deltas)}, Packed dispatches: {sum(len(d['packed']) for d in deltas)}")
print(f"Sum of slot medians: base={base_sum['sum_slot_medians_ns']/1e6:.3f} ms, packed={pack_sum['sum_slot_medians_ns']/1e6:.3f} ms, delta={(pack_sum['sum_slot_medians_ns']-base_sum['sum_slot_medians_ns'])/1e6:+.3f} ms")
print(f"Per-step GPU median: base={base_sum['gpu_median_ns']/1e6:.3f} ms, packed={pack_sum['gpu_median_ns']/1e6:.3f} ms, delta={(pack_sum['gpu_median_ns']-base_sum['gpu_median_ns'])/1e6:+.3f} ms")
print(f"Per-step detail wall median: base={base_sum['wall_median_ns']/1e6:.3f} ms, packed={pack_sum['wall_median_ns']/1e6:.3f} ms, delta={(pack_sum['wall_median_ns']-base_sum['wall_median_ns'])/1e6:+.3f} ms")

print("\n=== ONLY IN PACKED (base == []) ===")
only_packed_ns = 0
for d in deltas:
    if not d["base"]:
        only_packed_ns += d["delta_ns"]
        cats = sorted({x["category"] for x in d["packed"]})
        pipes = sorted({x["pipeline"] for x in d["packed"]})
        tiles = sorted({tuple(x["tile_sizes"]) for x in d["packed"]})
        print(f"  {d['signature']:55s} calls={len(d['packed']):2d} cat={cats} pipe={pipes} tiles={tiles} delta={d['delta_ns']/1e6:+.3f} ms")
print(f"Subtotal only_in_packed: {only_packed_ns/1e6:+.3f} ms")

print("\n=== ONLY IN BASE (packed == []) ===")
only_base_ns = 0
for d in deltas:
    if not d["packed"]:
        only_base_ns += d["delta_ns"]
        cats = sorted({x["category"] for x in d["base"]})
        pipes = sorted({x["pipeline"] for x in d["base"]})
        tiles = sorted({tuple(x["tile_sizes"]) for x in d["base"]})
        print(f"  {d['signature']:55s} calls={len(d['base']):2d} cat={cats} pipe={pipes} tiles={tiles} delta={d['delta_ns']/1e6:+.3f} ms")
print(f"Subtotal only_in_base: {only_base_ns/1e6:+.3f} ms")

print("\n=== IN BOTH: check count / pipeline / tile differences ===")
diff_both_ns = 0
same_both_ns = 0
for d in deltas:
    if d["base"] and d["packed"]:
        bp = sorted({(x["pipeline"], tuple(x["tile_sizes"])) for x in d["base"]})
        pp = sorted({(x["pipeline"], tuple(x["tile_sizes"])) for x in d["packed"]})
        if len(d["base"]) != len(d["packed"]) or bp != pp:
            diff_both_ns += d["delta_ns"]
            print(f"  DIFF {d['signature']:50s} {len(d['base']):2d}->{len(d['packed']):2d} bp={bp} pp={pp} delta={d['delta_ns']/1e6:+.3f} ms")
        else:
            same_both_ns += d["delta_ns"]
print(f"Subtotal diff_in_both: {diff_both_ns/1e6:+.3f} ms")
print(f"Subtotal exact_same_in_both: {same_both_ns/1e6:+.3f} ms")

print("\n=== TOP 15 REGRESSIONS IN EXACT_SAME ===")
same_rows = [d for d in deltas if d["base"] and d["packed"] and len(d["base"]) == len(d["packed"]) and sorted({(x["pipeline"], tuple(x["tile_sizes"])) for x in d["base"]}) == sorted({(x["pipeline"], tuple(x["tile_sizes"])) for x in d["packed"]})]
for d in sorted(same_rows, key=lambda r: r["delta_ns"], reverse=True)[:15]:
    b_tot = sum(x["median_ns"] for x in d["base"]) / 1e6
    p_tot = sum(x["median_ns"] for x in d["packed"]) / 1e6
    print(f"  {d['signature']:55s} calls={len(d['base']):2d} cat={d['base'][0]['category']:14s} base={b_tot:6.3f} packed={p_tot:6.3f} delta={d['delta_ns']/1e6:+6.3f} ms ({p_tot/b_tot:.2f}x)")
