"""Compare the original and packed dX layouts in ABBA order on Android."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from statistics import median

from collect import compile_phase
from dispatch import DISPATCH
from sweep import BENCH, HERE, adb, check, run, shell, write_json


def flow_layout(flow, profile_label):
    mapping = json.loads((HERE / f"{profile_label}-dispatch-map.json").read_text(encoding="utf-8"))
    packed_tags = {d["tag"] for d in mapping["source_dots"] if d["logical_transposed_weight"]}
    targets = {name.split("_matmul_", 1)[1] for name, info in mapping["dispatch_metadata"].items()
               if packed_tags.intersection(info["dot_tags"])}
    text = flow.read_text(encoding="utf-8")
    rows = []
    for segment in re.split(r"(?=^  flow\.executable )", text, flags=re.M)[1:]:
        name = re.search(r"flow\.executable\.export public @(\w+)", segment)
        if name is None or "_matmul_" not in name[1]:
            continue
        signature = name[1].split("_matmul_", 1)[1]
        if signature not in targets:
            continue
        shape = signature.split("_", 1)[0]
        contraction = next((line.strip() for line in segment.splitlines() if " = linalg.matmul " in line), None)
        if contraction is None:
            continue
        types = re.findall(r"tensor<([^>]+)>", contraction.partition(" outs(")[0])
        if len(types) != 2:
            continue
        _, n, k = map(int, shape.split("x"))
        rhs = tuple(map(int, types[1].split("x")[:-1]))
        indexed_nk = "(d1, d2)>" in contraction
        rows.append({"dispatch": name[1], "rhs": types[1], "indexing": "N,K" if rhs == (n, k) and indexed_nk else (
            "K,N" if rhs == (k, n) and not indexed_nk else "unresolved"), "linalg": contraction})
    return rows


def attach_config(layouts, config):
    text = config.read_text(encoding="utf-8")
    for row in layouts:
        name = re.escape(row["dispatch"])
        info = re.search(rf"func\.func @{name}\(\).*translation_info = ([^\n]+)", text)
        if info:
            row["translation_info"] = info[1].strip().removesuffix(" {").removesuffix("}").strip()


def ablate(args):
    raw = json.loads((HERE / "sweep-results.json").read_text(encoding="utf-8"))
    result = max((r for r in raw["summary"] if r["best"]["mali"]),
                 key=lambda r: r["medians_images_per_s"][r["best"]["mali"]])
    batch, steps, case = result["batch"], result["steps"], result["best"]["mali"]
    label = f"profile-b{batch}-{case.removeprefix('mali-')}"
    profile = json.loads((HERE / f"{label}-summary.json").read_text(encoding="utf-8"))
    assert profile["attributed_flop_per_update"] == profile["model_matmul_flop_per_update"]
    share = profile["logical_transpose_dx_share"]
    if share < 0.10:
        print(f"Skip packing experiment: transposed-weight dX share {share:.2%}")
        return

    sources = ("vision_models.py", "vision_trial.py")
    for file in sources:
        adb("push", BENCH / file, args.phone_dir / file)
    flags = ("--vit-pack-dx",)
    timed = []
    archive = {"batch": batch, "steps": steps, "precision": case.removeprefix("mali-"), "order": "ABBA",
               "profile_source": f"{label}-summary.json", "baseline_transposed_dx_share": share, "trials": timed,
               "source_sha256": {name: hashlib.sha256((BENCH / name).read_bytes()).hexdigest() for name in sources},
               "battery_before": shell("dumpsys", "battery").splitlines()}
    for index, letter in enumerate("ABBA", 1):
        row = run(args, batch, steps, case, f"layout-b{batch}-s{steps}-{index}-{letter}",
                  extra_flags=flags if letter == "B" else ())
        assert row["train_s"] >= raw["manifest"]["min_window_s"] and row["vit_pack_dx"] == (letter == "B")
        timed.append(dict(row, layout=letter))
        write_json(HERE / "layout-abba.json", archive)

    controls = raw["numerical_24_steps"][str(batch)]
    unpacked = run(args, batch, 24, case, f"layout-check-b{batch}-A", export=True)
    packed = run(args, batch, 24, case, f"layout-check-b{batch}-B", export=True, extra_flags=flags)
    for layout, row in (("A", unpacked), ("B", packed)):
        graph = args.scratch / f"{row['label']}.mlir"
        flow = compile_phase(args, graph, "flow")
        config = compile_phase(args, graph, "executable-configurations")
        layouts = flow_layout(flow, label)
        attach_config(layouts, config)
        stem = graph.read_text(encoding="utf-8")
        assert stem.count("stablehlo.optimization_barrier") == (13 if layout == "B" else 0)
        archive[f"ir_{layout}"] = {"stablehlo_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
                                    "flow_sha256": hashlib.sha256(flow.read_bytes()).hexdigest(),
                                    "configuration_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                                    "barriers": [line.strip() for line in stem.splitlines() if "stablehlo.optimization_barrier" in line],
                                    "dx_contractions": layouts,
                                    "flow_dispatch_count": len(DISPATCH.findall(flow.read_text(encoding="utf-8")))}
    archive["numerical_24_steps"] = {"unpacked": unpacked, "packed": packed,
                                     "packed_vs_unpacked": check(args, packed, unpacked),
                                     "packed_vs_cpu_fp32": check(args, packed, controls["cpu-fp32"]),
                                     "packed_vs_cpu_same_precision": check(args, packed, controls[case.replace("mali-", "cpu-")])}
    medians = {letter: median(r["examples_per_s"] for r in timed if r["layout"] == letter) for letter in "AB"}
    archive.update(median_images_per_s=medians, packed_over_unpacked=medians["B"] / medians["A"],
                   battery_after=shell("dumpsys", "battery").splitlines())
    write_json(HERE / "layout-abba.json", archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    ablate(parser.parse_args())
