# Reproduce the Tiny ViT sweep

Use the Y36m workspace from the [CIFAR-10 procedure](../../../VISION.md#reproduce-on-android). The normal package and the separately prepared [timestamp package](../resnet-investigation/REPRODUCE.md) are installed as `pjrt/` and `trace-pjrt/` in that workspace. Keep both worker binaries, the compiler and the prepared dataset fixed across the campaign.

```powershell
$d = 'benchmarks/data/vision-y36m/vit-sweep'
$phone = (Get-Content build/vision-phone-dir.txt -Raw).Trim()
python -B -u "$d/sweep.py" --phone-dir $phone --scratch build/vit-sweep
python -B -u "$d/collect.py" --phone-dir $phone --scratch build/vit-sweep
python -B -u "$d/ablate.py" --phone-dir $phone --scratch build/vit-sweep
python -B "$d/report.py"
```

Use a fresh scratch directory for a fresh timing campaign. Reuse that directory with the same source, phone and compiler to resume an interruption. Checkpoints, raw launcher logs and full compiler dumps stay in scratch. The archive retains the training trajectories, checkpoint difference and reference norms, allocator snapshots, dispatch timestamp samples, and the compiler evidence used to classify them. The fixed control is CPU FP32 batch 8 with 180 steps before each of the three sweeps.

The ablation runner reads the transposed-weight dX share from the fastest qualifying Mali profile. It runs only at shares of 10% or higher. A uses the default model path and B passes `--vit-pack-dx`.

`dispatch.py <profile-label>` regenerates a dispatch CSV and summary from its timestamp and dispatch-map JSONs. The dump with source locations is used only for attribution. The collector requires its Flow dispatch order to match the unannotated dump and the timed Vulkan dispatch names. Throughput trials use the normal worker with timestamp instrumentation disabled.
