"""Build the current PJRT revision and repeat the Y36m training comparison."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from run_y36m import ROOT, build_package, phone_root, ranker_arguments, revision, stage_ranker, training_record, write_json
from host_config import IREE_SOURCE


CASES = {"fp32-cpu": ("cpu", "fp32"), "mixed-cpu": ("cpu", "mixed"),
         "packed-mali": ("mali", "mixed-packed")}
ROUNDS = [("fp32-cpu", "mixed-cpu", "packed-mali"),
          ("mixed-cpu", "packed-mali", "fp32-cpu"),
          ("packed-mali", "fp32-cpu", "mixed-cpu")]


def adb(*args, timeout=90):
    return subprocess.check_output(["adb", *map(str, args)], text=True,
                                   encoding="utf-8", errors="replace", timeout=timeout).strip()


def shell(*args):
    return adb("shell", "-T", shlex.join(args))


def device_state():
    output = adb("shell", "-T", "dumpsys battery; dumpsys thermalservice; dumpsys display")
    return parse_device_state(output)


def parse_device_state(output):
    current = output.partition("Current temperatures from HAL:")[2]
    current = current.split("Current cooling devices", 1)[0]
    sensors = {name: float(value) for value, name in re.findall(
        r"mValue=([\d.]+), mType=\d+, mName=(CPU|GPU),", current)}
    battery = re.search(r"^\s*temperature:\s*(\d+)", output, re.M)
    status = re.search(r"Thermal Status:\s*(\d+)", output)
    power = dict(re.findall(r"(AC|USB|Wireless|Dock) powered:\s*(true|false)", output))
    screen = re.search(r"^\s*DisplayDeviceInfo\{[^\n]*\btype INTERNAL, [^\n]*?\bstate (\w+),", output, re.M)
    if len(sensors) != 2 or battery is None or status is None or not power or screen is None:
        raise RuntimeError("ADB did not return the Y36m thermal, battery, and display measurements")
    return {"cpu_c": sensors["CPU"], "gpu_c": sensors["GPU"], "battery_c": int(battery[1]) / 10,
            "thermal_status": int(status[1]), "externally_powered": "true" in power.values(),
            "screen": screen[1]}


def cooled(state, baseline, tolerance):
    return (state["thermal_status"] <= baseline["thermal_status"] and
            all(state[key] <= baseline[key] + tolerance for key in ("cpu_c", "gpu_c", "battery_c")))


def validate_conditions(state, require_unplugged):
    if state["screen"] != "OFF":
        raise RuntimeError(f"Expected the display to be off, got {state['screen']}")
    if require_unplugged and state["externally_powered"]:
        raise RuntimeError("External power detected. Use wireless ADB with the phone unplugged.")


def cooldown(baseline, args):
    start = time.monotonic()
    time.sleep(args.min_cooldown)
    while True:
        state = device_state()
        validate_conditions(state, args.require_unplugged)
        waited = time.monotonic() - start
        if cooled(state, baseline, args.temperature_tolerance):
            return state, round(waited, 1)
        if waited >= args.max_cooldown:
            raise RuntimeError(f"Device did not cool to the baseline tolerance: {state}")
        time.sleep(min(5, args.max_cooldown - waited))


def package_hashes(package):
    hashes = {}
    for path in sorted(package.rglob("*")):
        if path.is_file():
            with path.open("rb") as source:
                hashes[path.relative_to(package).as_posix()] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes


@contextmanager
def staged_package(phone, package, hashes):
    remote = shell("mktemp", "-d", f"{phone}/pjrt-rebench.XXXXXX")
    if not re.fullmatch(re.escape(phone) + r"/pjrt-rebench\.[A-Za-z0-9]{6}", remote):
        raise RuntimeError(f"Unexpected device staging path: {remote!r}")
    try:
        adb("push", *(sorted(package.iterdir())), remote + "/")
        actual = shell("sha256sum", *(f"{remote}/{name}" for name in hashes)).splitlines()
        if [line.split()[0] for line in actual] != list(hashes.values()):
            raise RuntimeError("Device package hashes differ from this run's fresh build")
        yield remote
    finally:
        try:
            shell("rm", "-rf", remote)
        except subprocess.SubprocessError as error:
            print(f"Could not clean up {remote}: {error}", file=sys.stderr)


def run_trial(output, remote, name, case, before, cooldown_s, args):
    platform, precision = CASES[case]
    spec = f"{remote}/reuse-gradients.mlir" if platform == "mali" else ""
    command = ["env", f"MALI_IREE_TUNING_SPEC={spec}", "sh", f"{remote}/run_on_phone.sh",
               *ranker_arguments(remote, platform, precision)]
    path = output / f"{name}.log"
    if path.exists():
        path.rename(path.with_suffix(f".failed-{time.time_ns()}.log"))
    print(f"RUN {name}, cooled {cooldown_s} s, {before}", flush=True)
    with path.open("w", encoding="utf-8") as log:
        subprocess.run(["adb", "shell", "-T", shlex.join(command)], stdout=log,
                       stderr=subprocess.STDOUT, timeout=240, check=True)
    report = training_record(case, path.read_text(encoding="utf-8"))
    if abs(report["eval_loss_after"] - 0.3545) > 0.001 or abs(report["ndcg_at_5"] - 0.9831) > 0.001:
        raise RuntimeError(f"Unexpected training results in {path}")
    after = device_state()
    validate_conditions(after, args.require_unplugged)
    print(f"PASS {name}, {report['total_train_s']:.3f} s, {after}", flush=True)
    return dict(trial=name, case=case, cooldown_s=cooldown_s, before=before, after=after, **report)


def throughput_comparisons(summary):
    cpu_case = min(("fp32-cpu", "mixed-cpu"), key=lambda case: summary[case]["median_s"])
    mali = summary["packed-mali"]
    mixed_cpu = summary["mixed-cpu"]
    round_ratios = [cpu / gpu for cpu, gpu in zip(mixed_cpu["seconds"], mali["seconds"], strict=True)]
    return {
        "best_cpu_case": cpu_case,
        "best_cpu_to_packed_mali_ratio": summary[cpu_case]["median_s"] / mali["median_s"],
        "mixed_cpu_to_packed_mali_ratio": mixed_cpu["median_s"] / mali["median_s"],
        "mixed_cpu_to_packed_mali_paired_round_ratios": round_ratios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phone-root", default=phone_root())
    parser.add_argument("--zig")
    parser.add_argument("--min-cooldown", type=int, default=30)
    parser.add_argument("--max-cooldown", type=int, default=300)
    parser.add_argument("--temperature-tolerance", type=float, default=3)
    parser.add_argument("--require-unplugged", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.min_cooldown <= args.max_cooldown or not 0 <= args.temperature_tolerance < float("inf"):
        parser.error("Use a positive cooldown range and a finite nonnegative temperature tolerance")

    for repository in (ROOT, IREE_SOURCE):
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repository):
            raise RuntimeError(f"Commit tracked source changes before benchmarking {repository}")
    provenance = {"source_revision": revision(ROOT), "iree_revision": revision(IREE_SOURCE),
                  "min_cooldown_s": args.min_cooldown, "max_cooldown_s": args.max_cooldown,
                  "temperature_tolerance_c": args.temperature_tolerance,
                  "require_unplugged": args.require_unplugged,
                  "device_serial": adb("get-serialno"),
                  "device_model": shell("getprop", "ro.product.model"),
                  "android_release": shell("getprop", "ro.build.version.release")}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    result = output / "results.json"
    package = output / "package"
    phone = args.phone_root.rstrip("/")
    if args.resume and result.exists():
        data = json.loads(result.read_text(encoding="utf-8"))
        if data["provenance"] != provenance or data["package_sha256"] != package_hashes(package):
            raise RuntimeError("Source, device conditions, or package changed. Use a fresh output directory.")
        hashes = data["package_sha256"]
    else:
        build_package(package, args.zig)
        stage_ranker(package)
        (package / "reuse-gradients.mlir").write_bytes((HERE / "reuse-gradients.mlir").read_bytes())
        hashes = package_hashes(package)
        data = {"provenance": provenance, "package_sha256": hashes, "rounds": ROUNDS, "trials": []}
    # Use a fresh device directory on every invocation, including resume.
    with staged_package(phone, package, hashes) as remote:
        shell("input", "keyevent", "KEYCODE_SLEEP")
        if "thermal_baseline" not in data:
            time.sleep(args.min_cooldown)
            data["thermal_baseline"] = device_state()
            validate_conditions(data["thermal_baseline"], args.require_unplugged)
            write_json(result, data)
        done = {record["trial"] for record in data["trials"]}
        for index, order in enumerate(ROUNDS, 1):
            for case in order:
                name = f"r{index}-{case}"
                if name not in done:
                    before, waited = cooldown(data["thermal_baseline"], args)
                    data["trials"].append(run_trial(output, remote, name, case, before, waited, args))
                    write_json(result, data)
        data["summary"] = {}
        for case in CASES:
            values = [trial["total_train_s"] for trial in data["trials"] if trial["case"] == case]
            data["summary"][case] = {"seconds": values, "median_s": statistics.median(values)}
        data.update(throughput_comparisons(data["summary"]))
        write_json(result, data)


if __name__ == "__main__":
    main()
