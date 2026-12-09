"""Capture whole-execution time and the packed dispatch profile."""
import json
from pathlib import Path
import re

from measure import HERE, cli, launch, step_samples
import dispatch
from collect import compile_phase, timestamp_rows
from sweep import adb, lines_with, write_json


def model(args, batch, precision, phase, *, packed=False, n=15, rotation=None):
    label = f"b{batch}-{precision}-{'packed' if packed else 'base'}-{phase}"
    if rotation is not None:
        label += f"-r{rotation}"
    file = HERE / f"{label}.json"
    if file.exists():
        return json.loads(file.read_text())
    phone = args.phone_dir
    remote = phone / "vit-followup"
    graph = remote / f"{label}.mlir"
    program = "vit_diagnostic_trial.py" if phase == "detail" else "vision_trial.py"
    command = ["--model", "tiny-vit", "--platform", "mali", "--precision", precision,
               "--batch", batch, "--steps", n, "--eval-examples", 8, "--eval-batch", 8, "--data", phone / "cifar10",
               "--checkpoint", remote / f"{label}.npy", "--stablehlo", graph, "--profile-dispatches"]
    if packed:
        command.append("--vit-pack-dx")
    condition, text = launch(args, label, program, command, phase, labels=phase == "detail")
    data = {"label": label, "batch": batch, "precision": precision, "packed": packed, "phase": phase, **condition}
    if condition["exit_code"]:
        raise RuntimeError(f"{label}: {text[-2500:]}")
    data["result"], = lines_with(text, "VISION_RESULT ")
    data["samples"] = step_samples(text, phase)
    adb("pull", graph, args.scratch / graph.name)
    if phase == "detail":
        debug = graph.with_stem(f"{graph.stem}-debug")
        adb("pull", debug, args.scratch / debug.name)
        flow = compile_phase(args, args.scratch / graph.name, "flow")
        tagged = args.scratch / f"{label}-tagged.mlir"
        dots = dispatch.tag_graph(args.scratch / debug.name, tagged, packed=packed)
        tag_flow = compile_phase(args, tagged, "flow", debug_info=True)
        dispatch.HERE = HERE
        write_json(HERE / f"{label}-timestamps.json", {"updates": timestamp_rows(text), **condition})
        dispatch.classify(label, flow, tag_flow, dots)
        config = compile_phase(args, args.scratch / graph.name, "executable-configurations")
        write_json(HERE / f"{label}-codegen.json", codegen(config, label))
    write_json(file, data)
    return data


def codegen(config, label):
    import hashlib
    text = config.read_text(encoding="utf-8")
    definitions = {}
    for func in re.split(r"(?=^        func\.func @)", text, flags=re.M)[1:]:
        body = re.split(r"^        }", func, maxsplit=1, flags=re.M)[0]
        name = re.match(r"        func\.func @(\w+)", body)[1]
        pipeline = re.search(r"\bpipeline = (\w+)", body)
        workgroup = re.search(r"workgroup_size = (\[[^]]+\])", body)
        lowering = [line.strip() for line in body.splitlines() if "lowering_config = " in line]
        contractions = [line.strip() for line in body.splitlines() if "linalg.matmul" in line]
        definitions[name] = {"pipeline": pipeline[1] if pipeline else None,
                             "workgroup": json.loads(workgroup[1]) if workgroup else None,
                             "lowering": lowering, "contractions": contractions,
                             "generic_ops": [line.strip() for line in body.splitlines() if "linalg.generic " in line]}
    profile = json.loads((HERE / f"{label}-dispatch-map.json").read_text())
    order = profile["timestamp_dispatch_order"]
    assert set(order) <= definitions.keys(), set(order) - definitions.keys()
    return {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "order": order, "executables": {name: definitions[name] for name in dict.fromkeys(order)}}


def model_suite(args):
    for batch in (16, 64):
        for index, phase in enumerate(("off", "whole", "whole", "off"), 1):
            model(args, batch, "mixed", phase, rotation=index)
    for packed in (False, True):
        model(args, 64, "mixed", "detail", packed=packed, n=7)


if __name__ == "__main__":
    model_suite(cli())
