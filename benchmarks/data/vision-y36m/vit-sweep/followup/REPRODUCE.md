# Reproduce the follow-up

Use the prepared Y36m workspace and pinned compiler from the [original sweep](../REPRODUCE.md). The diagnostic package is separate from `pjrt/`, and the temporary changes to the pinned IREE source are restored after the build. The Flow-chain experiment uses the original investigation's compiler shim to pass a pre-partitioned Flow graph to the same phone compiler. The Tensor size and dependency chain are independent of timestamp mode.

```powershell
$d = 'benchmarks/data/vision-y36m/vit-sweep/followup'
$s = 'build/vit-followup'
$p = (Get-Content build/vision-phone-dir.txt -Raw).Trim()
python -B "$d/build_diagnostic.py"
python -B "$d/build_diagnostic.py" --queue-phases
adb shell mkdir -p "$p/followup-pjrt" "$p/followup-queue-pjrt" "$p/vit-followup"
adb push "$s/diagnostic-pjrt/." "$p/followup-pjrt/"
adb push "$s/queue-pjrt/." "$p/followup-queue-pjrt/"
adb push "$d/device_trial.py" "$p/device_followup.py"
adb push "$d/chain_flow.py" "$p/chain_flow.py"
adb push "$d/../diagnostic_trial.py" "$p/vit_diagnostic_trial.py"
adb push benchmarks/vision_trial.py "$p/vision_trial.py"
adb push benchmarks/vision_models.py "$p/vision_models.py"
python -B "$d/measure.py" --phone-dir $p --scratch $s
python -B "$d/interleave.py" --phone-dir $p --scratch $s
python -B "$d/interleave.py" --phone-dir $p --scratch $s --phase-audit
python -B "$d/models.py" --phone-dir $p --scratch $s
Copy-Item "$s/frequency-*.trace" $d
python -B "$d/frequency_audit.py"
python -B "$d/report_followup.py"
```

The checked-in JSONs are the raw inputs to the report. Runners resume existing trials. Keep published results in a separate copy before taking a new campaign. Full compiler dumps and logs go in scratch. The archived per-dispatch codegen records retain pipeline, workgroup and lowering configurations. Each run records thermal status and battery state, and the interleaved samples also record each attempted GPU frequency read.
