# Reproduce the local ResNet-8 investigation

## Recompute the saved table

From the repository root, run `python benchmarks/data/vision-y36m/resnet-investigation/analyze_dispatch16.py`. This rebuilds `dispatch16.md` and `dispatch16.csv` from the saved timestamp samples, the Flow dispatch order, and the ungrouped StableHLO dimensions. The script verifies that every warm-up and measured update has the same 78 slots as the Flow module. It also checks each update's per-dispatch timestamps against the command-buffer total and checks the convolution iteration sizes against their Flow dispatch names.

## Prepare the diagnostic worker and import shim

Use the pinned IREE 3.11.0 Android build, an installed PJRT phone bundle, and the prepared CIFAR-10 data from the vision benchmark. The phone directory must contain `pjrt/`, `cifar10/` and the staged vision scripts. The temporary diagnostic worker uses a separate `trace-pjrt/` under the same directory. The wrapped IREE compiler still runs on the phone. [Vision benchmark setup](../../../VISION.md)

From the repository root, copy the saved Python scripts and `compiler_shim.c` into `build/resnet-investigation/`. The historical helpers use this scratch path. `build_trace.py` records the original Windows NDK location. Point its `--ndk` argument at the local NDK if the location differs. The script temporarily adds profiling to the pinned runtime while building and restores the tracked IREE files afterward. `explicit_conv.py` and `isolated_conv_rewrite.py` are historical, experiment-specific import shims.

```powershell
$archive = 'benchmarks/data/vision-y36m/resnet-investigation'
$scratch = 'build/resnet-investigation'
New-Item -ItemType Directory -Force $scratch | Out-Null
Copy-Item "$archive/*.py", "$archive/compiler_shim.c" -Destination $scratch
python "$scratch/build_trace.py"
$zig = 'build/pjrt-deps/zig-x86_64-windows-0.15.2/zig.exe'
& $zig cc -target aarch64-linux-gnu.2.28 -O2 "$scratch/compiler_shim.c" -o "$scratch/compiler-shim"
```

Set `$phone` to the prepared Android workspace, then stage the same worker and scripts. Use the vision benchmark's `prepare_cifar10.py` and shared model files if they have yet to be installed there.

```powershell
adb push "$scratch/trace-pjrt/." "$phone/trace-pjrt/"
adb push "$scratch/compiler-shim" "$phone/compiler-shim"
adb push "$scratch/native_trial.py" "$phone/native_trial.py"
adb push "$scratch/explicit_conv.py" "$phone/explicit_conv.py"
adb push "$scratch/profile_trial.py" "$phone/profile_trial.py"
adb shell -T "chmod 700 '$phone/compiler-shim' && mkdir -p '$phone/dispatch16-review'"
```

## Capture batch 16

The captured run uses one warm-up, seven measured FP32 updates, and two validation examples evaluated afterward. Conditions are sampled before launcher entry and after exit. The JSON export retains the raw numeric duration of each dispatch and command-buffer total. Keep temporary logs and checkpoints in `build/` or on the phone.

```powershell
$work = "$phone/dispatch16-review"
adb shell -T 'dumpsys thermalservice' > "$scratch/dispatch16-thermal-before.txt"
adb shell -T 'dumpsys battery' > "$scratch/dispatch16-battery-before.txt"
adb shell -T "sha256sum '$phone/trace-pjrt/mali_worker' '$phone/explicit_conv.py' '$phone/native_trial.py' '$phone/site-packages/iree/compiler/_mlir_libs/libIREECompiler.so'" > "$scratch/dispatch16-fingerprints.txt"
adb shell -T "RESNET_NATIVE=1 RESNET_COMPILER_SHIM='$phone/compiler-shim' RESNET_REWRITE_SCRIPT='$phone/explicit_conv.py' MALI_VULKAN_TIMESTAMPS=1 sh '$phone/trace-pjrt/run_on_phone.sh' --python '$phone/native_trial.py' --model resnet-8 --platform mali --precision fp32 --batch 16 --steps 7 --eval-examples 2 --eval-batch 2 --data '$phone/cifar10' --checkpoint '$work/output.npy' 2>&1" > "$scratch/dispatch16-measurement.txt"
adb shell -T 'dumpsys thermalservice' > "$scratch/dispatch16-thermal-after.txt"
adb shell -T 'dumpsys battery' > "$scratch/dispatch16-battery-after.txt"
adb pull "$work/resnet-b16-stablehlo.mlir" "$scratch/new-resnet-b16-stablehlo.mlir"
```

To generate Flow IR for that run, compile `$work/resnet-b16-stablehlo-explicit-linalg.mlir` using the bundle's glibc launcher and `iree-compile`. Pass `--iree-input-type=stablehlo --iree-hal-target-device=vulkan --iree-vulkan-target=mali-g57 --compile-to=flow`. Export the `MALI_GLIBC_LOADER`, `MALI_GLIBC_LIBRARIES`, `MALI_IREE_COMPILER` and `IREE_LLVM_EMBEDDED_LINKER_PATH` values from the bundle launcher so the embedded linker can start.

To import a new run, copy the analyzer and the two corresponding IR files to a separate output directory, preserving the two IR names above. Run the copied analyzer with `--capture-dir build/resnet-investigation`. It writes the new structured capture, Markdown and CSV into the directory containing the script.

## Earlier investigation data

`REPORT.md`, `investigation-results.json`, `split-profile-report.json` and `grad-probes.json` are the original on-device investigation artifacts. For the six three-update traces, use the same profile launcher and select batches 2, 8 and 16. Use `profile_trial.py` for the split graph, with `RESNET_NATIVE` absent, and `native_trial.py` plus the explicit import environment for the ungrouped graph. Save the results to the scratch directory as `trace-b{batch}.log` and `native-b{batch}.log`, respectively. `summarize.py` rebuilds the split profile report.

`run_long.py` regenerates the unprofiled 24-update trials and launches `grad_probe.py` for the isolated gradients. It reads the device workspace from `build/vision-phone-dir.txt`, and regenerates the temporary checkpoints used for the numeric comparisons. `assemble_report.py` assembles the historical comparisons, and `render_report.py` renders the report. The former also expects the non-instrumented worker at `build/vision-pjrt/mali_worker` and one JSON per earlier split trial at `build/vision-cifar10/resnet-8-b{batch}-mali-fp32-r1.json`. Those split trial records are available in the versioned sweep under `trials` with the same labels. [Original sweep results](../sweep-results.json)

## Im2col follow-up

The timed campaign uses the installed, uninstrumented `pjrt/` worker and the prepared CIFAR-10 workspace. The profiling campaign reuses the separately prepared `trace-pjrt/` worker from the earlier investigation. Both use the standard phone launcher and bundled compiler with an empty tuning spec and no compiler shim.

```powershell
$archive = 'benchmarks/data/vision-y36m/resnet-investigation'
python "$archive/run_im2col.py" --phone-dir $phone --scratch build/resnet-im2col/trials
python "$archive/validate_im2col.py" --phone-dir $phone --scratch build/resnet-im2col/check24 `
    --reference-dir build/vision-cifar10
Copy-Item build/resnet-im2col/check24/check24.json "$archive/im2col-check24.json"
python -B "$archive/report_im2col.py" --scratch build/resnet-im2col/trials
```

The 24-update checker uses the original CPU checkpoints when present and otherwise regenerates them. The runner keeps trial logs and weights in scratch. The report derives medians from the archived trial data and checks that the long-run batch-16 StableHLO matches the profiled graph.

For fresh timestamp data, use the batch-16 capture commands above with the following changes. Hash the two staged model scripts `vision_models.py` and `vision_trial.py` in place of the historical shim files. Invoke `vision_trial.py` through `trace-pjrt/run_on_phone.sh --python` with `--resnet-im2col --profile-dispatches --stablehlo "$work/profile.mlir"`, an empty `MALI_IREE_TUNING_SPEC`, and `MALI_VULKAN_TIMESTAMPS=1`. Use the same one warm-up, seven updates and two validation examples as the reference profile. Compile the exported `profile.mlir` directly through Flow and save the input and Flow output as `dispatch16-im2col-stablehlo.mlir` and `dispatch16-im2col-flow.mlir`.

Run `python -B "$archive/analyze_im2col.py"` to regenerate the table from the archived structured samples. To import a fresh scratch capture, supply `--capture-dir` as in the first round. The analyzer requires the same Flow execution order and shapes as the saved graph. The code-generation excerpts come from a separate compile of the same batch-16 `profile.mlir` with `--compile-to=executable-configurations`. The archive retains the translation and lowering records for dispatches 11, 164 and 192, plus the complete phase output fingerprint.

## Stem channel padding

Run the Round 2 timing and 24-update commands above before starting the pad4 campaign. The corresponding scratch directories contain the unpadded checkpoints for the same-algorithm comparisons. Use a fresh `--scratch` directory for a fresh timing run. Reuse it to resume an interrupted run with the same inputs.

```powershell
python -B "$archive/run_pad4.py" --phone-dir $phone --scratch build/resnet-pad4/final-trials `
    --round2 build/resnet-im2col/trials --round2-short build/resnet-im2col/check24
python -B "$archive/collect_pad4.py" build/resnet-pad4 --phone-dir $phone
python -B "$archive/report_pad4.py"
```

For a new diagnostic capture, add `--resnet-pad-stem` to the im2col profiling invocation. Keep the UTF-16 output as `dispatch16-measurement.txt`, the exported graph as `profile.mlir`, and the compiler outputs as `flow.mlir` and `executable-configurations.mlir` in `build/resnet-pad4`. Use `probe_pad4_stem.py` for the isolated stem comparison. The collector retains the Flow dispatch order and relevant compiler records with SHA-256 fingerprints of their source dumps.

From the archive alone, `python -B "$archive/analyze_im2col.py" --pad4 --capture-dir "$archive/pad4"` rebuilds the timestamp data and dispatch table. `report_pad4.py` regenerates the timing, numerical and evolution summaries. Raw training losses and final validation metrics are in `pad4-results.json`. Final weight relative L2 uses the squared difference and reference norms recorded in the JSON. The checkpoint arrays stay in scratch.
