"""Check the original 24-update CIFAR-10 numerical agreement separately from timing."""

import argparse
import json
from pathlib import Path, PurePosixPath

from run_im2col import CASES, START_STEPS, check_quality, shell, trial, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-dir", type=PurePosixPath, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, help="Use the original CPU FP32 sweep checkpoints when available")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    remote = args.phone_dir / "im2col-check24"
    shell("mkdir", "-p", remote)
    rows = []
    for batch in START_STEPS:
        ref_dir = args.reference_dir
        label = f"resnet-8-b{batch}-cpu-fp32-r1"
        if ref_dir and all((ref_dir / f"{label}.{ext}").is_file() for ext in ("json", "npy")):
            ref = json.loads((ref_dir / f"{label}.json").read_text(encoding="utf-8"))
        else:
            ref_dir = args.scratch
            ref = trial(args, batch, 24, CASES[0], 1, remote, cooldown_s=0)
        case_rows = []
        for case in CASES[1:]:
            candidate = trial(args, batch, 24, case, 1, remote, cooldown_s=0)
            candidate["quality_vs_cpu_native"] = check_quality(candidate, ref, args.scratch, reference_dir=ref_dir)
            case_rows.append(candidate)
            print(f"quality {candidate['label']}: {candidate['quality_vs_cpu_native']}", flush=True)
        rows.append({"batch": batch, "cpu_native": ref, "im2col": case_rows})
        write_json(args.scratch / "check24.json", rows)


if __name__ == "__main__":
    main()
