import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys

root = Path.cwd()
out = root / "build/resnet-investigation"
sys.path.insert(0, str(root / "benchmarks"))
from run_vision_y36m import wait_cool, thermal

remote = PurePosixPath((root / "build/vision-phone-dir.txt").read_text().strip())
pjrt = remote / "pjrt" / "run_on_phone.sh"
work = remote / "resnet-final-diag"

def adb(*args):
    subprocess.run(["adb", *map(str, args)], check=True)

def shell(words, log=None):
    subprocess.run(["adb", "shell", "-T", shlex.join(map(str, words))],
                   stdout=log, stderr=subprocess.STDOUT if log else None, check=True, timeout=240)

shim = [f"RESNET_COMPILER_SHIM={remote / 'compiler-shim'}"]
shell(["mkdir", "-p", work])
for file in ("native_long_trial.py", "grad_probe.py", "isolated_conv_rewrite.py"):
    adb("push", out / file, remote / file)

for batch in (2, 8, 16):
    modes = ("cpu", "native") if batch != 8 else ("native", "cpu")
    for label in modes:
        tag = f"run24-{label}-b{batch}"
        result = out / f"{tag}.json"
        if result.exists() and (out / f"{tag}.npy").exists():
            continue
        start_temp = wait_cool(20, 38)
        print(tag, start_temp["celsius"], flush=True)
        checkpoint = work / f"{tag}.npy"
        flags = ["--model", "resnet-8", "--precision", "fp32", "--batch", batch, "--steps", 24,
                 "--eval-examples", 128, "--eval-batch", 8, "--data", remote / "cifar10", "--checkpoint", checkpoint]
        if label == "native":
            cmd = ["env", "RESNET_NATIVE=1", *shim, f"RESNET_REWRITE_SCRIPT={remote / 'explicit_conv.py'}",
                   "MALI_ALLOCATOR_STATS=1", "sh", pjrt, "--python", remote / "native_long_trial.py", "--platform", "mali"]
        else:
            cmd = ["sh", pjrt, "--script", remote / "vision_trial.py", "--platform", "cpu"]
        path = out / f"{tag}.log"
        with path.open("w", encoding="utf-8") as log:
            shell(cmd + flags, log=log)
        text = path.read_text()
        row = json.loads(next(line.removeprefix("VISION_RESULT ") for line in text.splitlines() if line.startswith("VISION_RESULT ")))
        row["thermal_before"] = start_temp
        row["thermal_after"] = thermal()
        allocator = next((line.removeprefix("MALI_ALLOCATOR_STATS ") for line in text.splitlines()
                          if line.startswith("MALI_ALLOCATOR_STATS ")), None)
        row["iree_allocator"] = json.loads(allocator) if allocator else None
        print(f"{tag} {row['train_s']:.3f} s / {row['examples_per_s']:.2f} img/s", flush=True)
        adb("pull", checkpoint, out / f"{tag}.npy")
        result.write_text(json.dumps(row, indent=2) + "\n")

wait_cool(20, 38)
with (out / "grad-probe.log").open("w", encoding="utf-8") as log:
    shell(["env", *shim, f"RESNET_REWRITE_SCRIPT={remote / 'isolated_conv_rewrite.py'}", "sh", pjrt,
           "--python", remote / "grad_probe.py", work / "grads"], log=log)
adb("pull", work / "grads/grad-probes.json", out / "grad-probes.json")
