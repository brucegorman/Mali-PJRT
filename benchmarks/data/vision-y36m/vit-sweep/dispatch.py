"""Attribute Tiny ViT timestamps using matching on-phone Flow graphs."""

import csv
from collections import Counter
import ast
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2]
DISPATCH = re.compile(r"\bflow\.dispatch @\w+::@(\w+)\(")
TENSOR = re.compile(r"tensor<([0-9x]+)x\w+>")
DOT_DIMS = re.compile(r"contracting_dims = \[([\d, ]+)\] x \[([\d, ]+)\]")
LOC = re.compile(r"#loc(?:\d+)?\b")
GROUPS = ("Forward matmul", "dX matmul", "dW matmul", "Softmax", "LayerNorm", "Elementwise", "Copy", "Unclassified matmul")


def tag_graph(debug, output, *, packed=False):
    dots = []
    lines, declarations = [], []
    for line in debug.read_text(encoding="utf-8").splitlines():
        if " = stablehlo.dot_general " in line:
            ordinal = len(dots) + 1
            lhs, rhs, out = (tuple(map(int, shape.split("x"))) for shape in TENSOR.findall(line))
            dims = [tuple(map(int, a.split(","))) for a in DOT_DIMS.search(line).groups()]
            batching = "batching_dims = " in line
            stage = "Forward matmul" if ordinal <= 20 else (
                "dW matmul" if not batching and dims[0] in ((0,), (0, 1)) else "dX matmul")
            transpose = stage == "dX matmul" and len(rhs) == 2 and dims[1] == (1,)
            flop = 2 * math.prod(out) * math.prod(lhs[i] for i in dims[0])
            tag = f"vit_dot_{ordinal:02d}"
            loc = re.search(r"loc\((#loc\d+)\)$", line)
            definition = f'loc("{tag}"({loc[1]}))' if loc else f'loc("{tag}")'
            name = f"#loc{10000 + ordinal}"
            declarations.append(f"{name} = {definition}")
            dots.append({"tag": tag, "hlo": line.strip(), "stage": stage, "lhs_shape": lhs, "rhs_shape": rhs,
                         "out_shape": out, "contracting_dims": dims, "effective_flop": flop,
                         "logical_transposed_weight": transpose})
            line = f"{line[:loc.start()] if loc else line} loc({name})"
        lines.append(line)
    assert len(dots) == 59 and sum(r["logical_transposed_weight"] for r in dots) == (0 if packed else 13)
    output.write_text("\n".join(lines + declarations) + "\n", encoding="utf-8")
    return dots


def kernel_map(text, dots):
    definitions = dict(re.findall(r"^(#loc(?:\d+)?) = (.+)$", text, re.M))
    dot_by_tag = {r["tag"]: r for r in dots}
    model_text = (BENCH / "vision_models.py").read_text(encoding="utf-8")
    norm = next(n for n in ast.parse(model_text).body if isinstance(n, ast.FunctionDef) and n.name == "normalize")
    softmax_lines = {i for i, line in enumerate(model_text.splitlines(), 1) if "jax.nn.softmax(" in line}

    @lru_cache(None)
    def resolve(loc):
        source = definitions.get(loc, "")
        return source + " " + " ".join(resolve(ref) for ref in LOC.findall(source))

    def locations(lines):
        return " ".join(sorted({line[line.index("loc("):] for line in lines} |
                               {resolve(loc) for line in lines for loc in LOC.findall(line)}))

    output = {}
    for segment in re.split(r"(?=^  flow\.executable )", text, flags=re.M)[1:]:
        segment = re.split(r"^  }(?: loc\(.*\))?$", segment, maxsplit=1, flags=re.M)[0]
        exports = re.findall(r"flow\.executable\.export(?: public)? @(\w+)", segment)
        if not exports:
            continue
        name, = exports
        lines = [line for line in segment.splitlines() if "loc(" in line]
        contractions = [line for line in lines if re.search(r"linalg\.\w*matmul|iree_linalg_ext\.\w*attention", line)]
        source = locations(lines)
        direct = locations(contractions)
        tag_sets = [set(re.findall(r"vit_dot_\d+", s)) for s in (direct, source)]
        model_lines = {int(v) for v in re.findall(r'vision_models\.py":(\d+):', source)}
        # IREE's matvec_like label also covers ordinary multiply-and-reduce
        # kernels in LayerNorm, softmax and cross-entropy.
        is_matmul = "matmul" in name or bool(contractions)
        tags = tag_sets[0] or (tag_sets[1] if is_matmul else set())
        matches = [dot_by_tag[tag] for tag in sorted(tags)]
        if matches and len({r["stage"] for r in matches}) == 1:
            category = matches[0]["stage"]
        elif is_matmul:
            category = "Unclassified matmul"
        elif re.search(r"(?:copy|clone)", name):
            category = "Copy"
        elif "softmax" in source.lower() or model_lines & softmax_lines:
            category = "Softmax"
        elif any(norm.lineno < line <= norm.end_lineno for line in model_lines):
            category = "LayerNorm"
        elif re.search(r"(?:copy|transpose|clone)", name):
            category = "Copy"
        else:
            category = "Elementwise"
        output[name] = {"category": category, "dot_tags": sorted(tags),
                        "location_evidence": sorted(set(re.findall(r"vit_dot_\d+|\w+\.py\":\d+:|[^\s\"]*softmax[^\s\"]*", direct or source)))[:40],
                        "contractions": [line.strip() for line in contractions]}
    return output


def load(label, suffix):
    return json.loads((HERE / f"{label}-{suffix}.json").read_text(encoding="utf-8"))


def save(label, suffix, data):
    (HERE / f"{label}-{suffix}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def classify(label, flow, tagged_flow, dots):
    original = flow.read_text(encoding="utf-8")
    tagged = tagged_flow.read_text(encoding="utf-8")
    order = DISPATCH.findall(original)
    if order != DISPATCH.findall(tagged):
        raise ValueError("Debug locations changed the Flow dispatch sequence")
    capture = load(label, "timestamps")
    measured_order = [name for name, _ in capture["updates"][0]["dispatches"]]
    assert Counter(order) == Counter(measured_order), (Counter(order) - Counter(measured_order), Counter(measured_order) - Counter(order))
    mapping = {"flow_dispatch_order": order, "timestamp_dispatch_order": measured_order,
               "source_dots": dots, "dispatch_metadata": kernel_map(tagged, dots)}
    save(label, "dispatch-map", mapping)
    render(label, capture, mapping)


def render(label, raw, mapping):
    updates = raw["updates"]
    totals = [sum(c[3] + c[4] for c in u["command_buffers"]) for u in updates]
    wall = median(u["wall_ns"] for u in updates)
    gpu = median(totals)
    dot_by_tag = {d["tag"]: d for d in mapping["source_dots"]}
    rows = []
    for index, name in enumerate(mapping["timestamp_dispatch_order"]):
        metadata = mapping["dispatch_metadata"][name]
        tags = metadata["dot_tags"]
        # Executable deduplication can retain one representative dot location for
        # several call sites. Each measured occurrence executes the contraction.
        flop = sum(dot_by_tag[tag]["effective_flop"] for tag in tags)
        ns = median(u["dispatches"][index][1] for u in updates)
        rows.append({"slot": index + 1, "dispatch": name, "category": metadata["category"], "median_ns": ns,
                     "effective_flop": flop, "effective_gflops": flop / ns if ns and flop else None,
                     "logical_transposed_weight": any(dot_by_tag[tag]["logical_transposed_weight"] for tag in tags),
                     "dot_tags": " ".join(tags)})
    rows.sort(key=lambda r: r["median_ns"], reverse=True)
    sum_ns = sum(r["median_ns"] for r in rows)
    with (HERE / f"{label}-dispatch.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=(*rows[0], "gpu_share"))
        writer.writeheader()
        writer.writerows(dict(r, gpu_share=r["median_ns"] / sum_ns) for r in rows)
    all_flop = sum(dot["effective_flop"] for dot in mapping["source_dots"])
    covered = sum(r["effective_flop"] for r in rows)
    possible_transpose_ns = sum(r["median_ns"] for r in rows if r["logical_transposed_weight"])
    phases = []
    for group in GROUPS:
        subset = [r for r in rows if r["category"] == group]
        flop, ns = (sum(r[k] for r in subset) for k in ("effective_flop", "median_ns"))
        phases.append({"category": group, "count": len(subset), "total_ns": ns, "share": ns / sum_ns,
                       "effective_flop": flop, "effective_gflops": flop / ns if flop and ns else None})
    save(label, "summary", {"count": len(rows), "wall_median_ns": wall, "gpu_median_ns": gpu,
                            "median_gap_ns_per_dispatch": (wall - gpu) / len(rows), "sum_slot_medians_ns": sum_ns,
                            "model_matmul_flop_per_update": all_flop, "attributed_flop_per_update": covered,
                            "effective_gflops_wall": all_flop / wall, "effective_gflops_gpu": all_flop / gpu,
                            "logical_transpose_dx_ns": possible_transpose_ns, "logical_transpose_dx_share": possible_transpose_ns / sum_ns,
                            "explicit_copy_count_per_update": [sum(c[1] for c in u["command_buffers"]) for u in updates],
                            "explicit_copy_ns_per_update": [sum(c[4] for c in u["command_buffers"]) for u in updates], "phases": phases})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    args = parser.parse_args()
    render(args.label, load(args.label, "timestamps"), load(args.label, "dispatch-map"))
