"""Group detail-mode dispatch deltas for batch 64 Tiny ViT; report off-mode wall time separately."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FOLLOWUP = ROOT / "benchmarks/data/vision-y36m/vit-sweep/followup"
SWEEP = ROOT / "benchmarks/data/vision-y36m/vit-sweep"
OUT_DIR = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    deltas = load_json(FOLLOWUP / "layout-deltas.json")
    base_sum = load_json(FOLLOWUP / "b64-mixed-base-detail-summary.json")
    pack_sum = load_json(FOLLOWUP / "b64-mixed-packed-detail-summary.json")
    abba = load_json(SWEEP / "layout-abba.json")

    base_slots_total = sum(x["median_ns"] for d in deltas for x in d["base"])
    pack_slots_total = sum(x["median_ns"] for d in deltas for x in d["packed"])
    gpu_delta_ns = pack_sum["gpu_median_ns"] - base_sum["gpu_median_ns"]
    slots_delta_ns = pack_slots_total - base_slots_total
    detail_wall_delta_ns = pack_sum["wall_median_ns"] - base_sum["wall_median_ns"]

    abba_base_ms = 64_000.0 / abba["median_images_per_s"]["A"]
    abba_pack_ms = 64_000.0 / abba["median_images_per_s"]["B"]
    abba_wall_delta_ms = abba_pack_ms - abba_base_ms

    # Print all signatures to inspect every single difference cleanly
    print(f"ABBA off wall delta: {abba_base_ms:.3f} -> {abba_pack_ms:.3f} ms ({abba_wall_delta_ms:+.3f} ms)")
    print(f"Detail wall delta:   {base_sum['wall_median_ns']/1e6:.3f} -> {pack_sum['wall_median_ns']/1e6:.3f} ms ({detail_wall_delta_ns/1e6:+.3f} ms)")
    print(f"Detail GPU med diff: {base_sum['gpu_median_ns']/1e6:.3f} -> {pack_sum['gpu_median_ns']/1e6:.3f} ms ({gpu_delta_ns/1e6:+.3f} ms)")
    print(f"Sum slot medians:    {base_slots_total/1e6:.3f} -> {pack_slots_total/1e6:.3f} ms ({slots_delta_ns/1e6:+.3f} ms)")
    print()

    # Classify each signature into:
    # (a) new dispatches (base == [])
    # (b) signature-changed / count-changed / pipeline-or-tile-changed (packed == [], or len/pipeline/tile differs)
    # (c) signature-identical (same name suffix, same count, same pipeline and tile_sizes)
    cat_a = []
    cat_b = []
    cat_c = []
    for d in deltas:
        if not d["base"]:
            cat_a.append(d)
        elif not d["packed"]:
            cat_b.append(d)
        else:
            bp = sorted((x["pipeline"], tuple(x["tile_sizes"])) for x in d["base"])
            pp = sorted((x["pipeline"], tuple(x["tile_sizes"])) for x in d["packed"])
            if len(d["base"]) != len(d["packed"]) or bp != pp:
                cat_b.append(d)
            else:
                cat_c.append(d)

    # Also check slot-level split within count-changed signatures in cat_b:
    # For transpose_4096x64_f32 (1->7) and reduction_4096x64_f32 (16->22), the extra 6+6 calls
    # exist ONLY in packed (replaced LayerNorm reduction / fused epilogue), whereas the 1+16 original calls
    # kept their signature. Report both whole-signature classification and per-occurrence check.
    def stats(rows, label):
        b_cnt = sum(len(d["base"]) for d in rows)
        p_cnt = sum(len(d["packed"]) for d in rows)
        b_ns = sum(x["median_ns"] for d in rows for x in d["base"])
        p_ns = sum(x["median_ns"] for d in rows for x in d["packed"])
        d_ns = p_ns - b_ns
        return {
            "label": label,
            "signatures": len(rows),
            "base_dispatches": b_cnt,
            "packed_dispatches": p_cnt,
            "base_ms": b_ns / 1e6,
            "packed_ms": p_ns / 1e6,
            "delta_ms": d_ns / 1e6,
            "pct_of_slots_delta": 100.0 * d_ns / slots_delta_ns,
            "pct_of_gpu_median_delta": 100.0 * d_ns / gpu_delta_ns,
        }

    summary_cats = []
    for s in [stats(cat_a, "(a) New signatures in packed"),
              stats(cat_b, "(b) Signature-changed / removed / count-changed"),
              stats(cat_c, "(c) Signature-identical (shape, pipeline, tile, count identical)")]:
        print(s)
        summary_cats.append(s)

    print("\nAll cat_b signatures:")
    cat_b_detail = []
    for d in cat_b:
        b_ms = sum(x["median_ns"] for x in d["base"]) / 1e6
        p_ms = sum(x["median_ns"] for x in d["packed"]) / 1e6
        print(f"  {d['signature']:40s} {len(d['base']):2d} ({b_ms:6.3f}ms) -> {len(d['packed']):2d} ({p_ms:6.3f}ms) delta={d['delta_ns']/1e6:+6.3f}ms")
        cat_b_detail.append({
            "signature": d["signature"],
            "base_calls": len(d["base"]),
            "packed_calls": len(d["packed"]),
            "base_ms": b_ms,
            "packed_ms": p_ms,
            "delta_ms": d["delta_ns"] / 1e6,
        })

    # Wait: also check if any SAME-count signature in cat_c has different operand ordering or anything subtle (e.g. 64x64x10 / 10x64x64!)
    print("\nAll matmul/batch_matmul/elementwise in cat_c (top 15 by delta):")
    top_cat_c = []
    for d in sorted(cat_c, key=lambda r: r["delta_ns"], reverse=True)[:15]:
        b_ms = sum(x["median_ns"] for x in d["base"]) / 1e6
        p_ms = sum(x["median_ns"] for x in d["packed"]) / 1e6
        print(f"  {d['signature']:45s} {len(d['base']):2d} calls: {b_ms:6.3f} -> {p_ms:6.3f} ms ({p_ms/b_ms:.2f}x) delta={d['delta_ns']/1e6:+6.3f}ms")
        top_cat_c.append({
            "signature": d["signature"],
            "category": d["base"][0]["category"],
            "calls": len(d["base"]),
            "base_ms": b_ms,
            "packed_ms": p_ms,
            "ratio": p_ms / b_ms,
            "delta_ms": d["delta_ns"] / 1e6,
            "pipeline": d["base"][0]["pipeline"],
            "tile_sizes": d["base"][0]["tile_sizes"],
        })

    out = {
        "comparison_scope": "Detail-mode dispatch deltas and off-mode wall deltas are separate observations.",
        "references": {
            "abba_off_base_ms": abba_base_ms,
            "abba_off_packed_ms": abba_pack_ms,
            "abba_off_wall_delta_ms": abba_wall_delta_ms,
            "detail_wall_delta_ms": detail_wall_delta_ns / 1e6,
            "detail_gpu_median_delta_ms": gpu_delta_ns / 1e6,
            "sum_slot_medians_delta_ms": slots_delta_ns / 1e6,
        },
        "categories": summary_cats,
        "cat_a_signatures": [
            {
                "signature": d["signature"],
                "category": d["packed"][0]["category"],
                "packed_calls": len(d["packed"]),
                "packed_ms": sum(x["median_ns"] for x in d["packed"]) / 1e6,
                "pipeline": sorted({x["pipeline"] for x in d["packed"]}),
                "tile_sizes": sorted({tuple(x["tile_sizes"]) for x in d["packed"]}),
            }
            for d in cat_a
        ],
        "cat_b_signatures": cat_b_detail,
        "cat_c_top15": top_cat_c,
    }
    (OUT_DIR / "study_b_part1_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
