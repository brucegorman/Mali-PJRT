"""Inspect exact Stream IR dispatches, resource bindings, offsets, and producers for matmul_192x64x4096 in base vs packed."""

import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def extract_dispatch_info(mlir_path, target_substr):
    text = mlir_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    matches = []
    for i, line in enumerate(lines):
        if target_substr in line and "stream.cmd.dispatch" in line:
            block = [lines[i]]
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("}"):
                block.append(lines[j])
                j += 1
            if j < len(lines):
                block.append(lines[j])
            # Extract resources passed in block
            bindings = []
            for bl in block[1:]:
                m = re.search(r"(%\w+)\[%c(\d+) for %c(\d+)\].*?:\s*(!stream\.resource<[^>]+>)\{([^}]+)\}", bl)
                if m:
                    var, off, length, rtype, rsize = m.groups()
                    off_i = int(off)
                    len_i = int(length)
                    # find producer earlier in function
                    producer = None
                    for k in range(i - 1, -1, -1):
                        if f"{var}" in lines[k] and ("stream.cmd.dispatch" in lines[k] or "stream.resource.alloca" in lines[k] or "func.func" in lines[k]):
                            # Check if another dispatch wrote to `var` around that offset
                            if "stream.cmd.dispatch" in lines[k]:
                                # scan lines k..i for same var+off
                                chunk = "\n".join(lines[k:min(i, k + 15)])
                                if f"{var}[%c{off_i}" in chunk or (off_i == 0 and f"{var}[%c0" in chunk):
                                    producer = lines[k].strip()
                                    break
                    bindings.append({
                        "var": var,
                        "offset": off_i,
                        "offset_mod_64": off_i % 64,
                        "offset_mod_256": off_i % 256,
                        "length": len_i,
                        "resource_type": rtype,
                        "resource_size": rsize,
                        "same_offset_producer": producer,
                    })
            matches.append({
                "line_no": i + 1,
                "header": line.strip(),
                "bindings": bindings,
                "context_prev_5_dispatches": [
                    l.strip() for l in lines[max(0, i - 45) : i] if "stream.cmd.dispatch" in l
                ][-5:],
            })
    return matches


def main():
    out = {
        "base": extract_dispatch_info(RAW / "studyB-base-stream.mlir", "192x64x4096"),
        "packed": extract_dispatch_info(RAW / "studyB-packed-stream.mlir", "192x64x4096"),
    }
    (HERE / "study_b_stream_192x64x4096.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for side in ("base", "packed"):
        print(f"=== {side.upper()} ===")
        for m in out[side]:
            print(" ", m["header"])
            for b in m["bindings"]:
                print("   ", b)
            print("   prev dispatches:", m["context_prev_5_dispatches"][-3:])


if __name__ == "__main__":
    main()
