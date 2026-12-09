"""Collect and archive the interleaved chains."""
import json
from measure import HERE, cli, launch, step_samples
from sweep import adb, write_json


def main(args):
    adb("push", HERE / "interleave_device.py", args.phone_dir / "interleave_device.py")
    archive = HERE / ("interleaved-queue.json" if args.phase_audit else "interleaved.json")
    rows = json.loads(archive.read_text()) if archive.exists() else {}
    for n in ((400,) if args.phase_audit else (1, 100, 400)):
        if str(n) in rows:
            continue
        label = f"interleaved-{'queue-' if args.phase_audit else ''}{n}"
        parameters = [args.phone_dir, n, 12] + (["phases"] if args.phase_audit else [])
        condition, text = launch(args, label, "interleave_device.py", parameters, cooldown=5, worker=False)
        if condition["exit_code"]:
            raise RuntimeError(text[-2500:])
        samples = [json.loads(line.removeprefix("CHAIN_SAMPLE ")) for line in text.splitlines() if line.startswith("CHAIN_SAMPLE ")]
        assert len(samples) == 36
        for sample in samples:
            sample.update(step_samples("\n".join(sample.pop("lines")), sample["mode"])[0])
            if sample["mode"] == "detail":
                assert sum(c[0] for c in sample["dispatches"]) == n
        source = f"/data/misc/perfetto-traces/jax-mali-frequency-{n}.trace"
        trace = args.scratch / f"frequency-{n}.trace"
        if not args.phase_audit:
            try:
                adb("pull", source, trace)
            except Exception as exc:
                condition["trace_error"] = str(exc)
        rows[str(n)] = {"samples": samples, "conditions": condition}
        write_json(archive, rows)


if __name__ == "__main__":
    main(cli())
