# Campaign C: Controlled training on the vivo Y36m

[FINAL_TABLE.md](FINAL_TABLE.md) is the paper's throughput table. It identifies the source, sampler state and CPU denominator of each entry and reports first-attempt and rerun policies side by side. The Main sweep compares configurations at its originally selected CPU affinity. Issue 1 expands CPU affinity coverage, and Issue 2 checks the HWCPipe sampler. The stages do not share a run-by-run CPU/GPU pairing.

## Process controls and exclusions

The phone ran screen-off and in airplane mode. Before each run the harness used `am kill-all`, cooled for at least 20 s, and gated on CPU/GPU temperatures at most 38 C and nominal Android thermal status. The main configurations ran three times in rotated order with training windows of at least 10 s. An in-process monitor sampled system and benchmark process CPU times from `/proc` at approximately 1 s intervals. See [device record](device_state_control.json), [control code](campaign_control.py), and [main runner](run_main_sweep.py).

The recorded retry rule used background CPU, independent of throughput: mean above 5% or a bin maximum above 15% (prefer bins at least 250 ms). Each flagged trial could rerun once, even if the replacement remained above threshold. The startup record documents the thresholds. No independently timestamped preregistration was retained. The five residual Main retries and their rates are listed in [FINAL_TABLE.md](FINAL_TABLE.md). The [anomaly log](flagged_anomalies.json) preserves first attempts, including those from follow-up stages. The Main CPU b8 control ranged 146.03 to 154.88 img/s, a 5.76% range relative to its median. This within-stage control cannot rule out drift between stages.

## Baselines and numerical checks

The [thread probe](step0_thread_probes.json) samples per-thread CPU ticks and last-executed CPU from `/proc` at about 50 ms intervals. The default Tiny ViT probe had 38 observed threads, with roughly eight substantially active workers after identifying the benchmark and monitor threads. The two-big-core configuration had 12 observed threads and roughly two substantial workers. The samples do not identify all threads as XLA workers, establish simultaneous execution, or assign time to specific cores. In the [b16 affinity sweep](step0_cpu_affinity.json), FP32 medians were 76.48 img/s (default), 159.84 (`NPROC=2`, all cores eligible), and 163.05 (two A76 cores). Thread-pool size and placement are both plausible contributors.

[Issue 1](followup/README.md) found different CPU winners for different workloads. The [24-step checks](main_sweep_results.json) compare both Mali ViT precisions with CPU FP32 and matched precision, the MLP with CPU checkpoints, and ResNet pad4 with native CPU convolution. All reported checks pass the recorded tolerances. Native ResNet fails before it can be timed ([compiler log](raw/resnet-b16-mali-fp32-oob-native.log)).

## Study A: Whole-execution timestamps

[Raw quartets and estimates](study_a_results.json) compare off and whole with five on-device ABBA quartets for each batch. The primary paired contrast below is the median of the within-quartet differences between the two arm means. Exact percentile resampling draws five intact quartets with replacement, using each sampled quartet for both arms. The arm medians and secondary pooled contrasts are also reported in the JSON.

| Batch | Off median (img/s) | Whole median (img/s) | Median paired difference (95% CI, img/s) |
|---|---:|---:|---:|
| 16 | 297.80 | 283.39 | -17.78 [-49.72, +4.08] |
| 64 | 477.47 | 466.25 | -11.52 [-12.13, +3.54] |

Both robust paired intervals cross zero, and neither batch shows a clear throughput benefit from whole mode. The pooled-median contrast at b64 and the paired-mean contrast at b16 instead exclude zero on the slower side. The five blocks and fixed ABBA order limit inference.

## Study B: Weight prepacking

[Part 1](study_b_part1_results.json) keeps separate the original off-mode ABBA wall increase (+142.41 ms) and the detail-mode increase in GPU timestamp sums (+104.61 ms in the median per-step sum). No across-mode subtraction can assign this difference to the host. The detail trace compares dispatch names, counts, pipelines and tiles. Matching signatures does not establish identical shaders or memory traffic.

In the [controlled Part 2](study_b_part2_results.json) off-mode comparison, unpacked and packed b64 mixed took 134.32 and 291.53 ms/step. Median GPU active cycles fell from 111.45 to 100.92 million/step and active-cycle rate from 829.90 to 347.09 million cycles/s. Active-cycle rate divides sampled GPU active cycles by training wall time, so it combines actual clock rate and active duty cycle. In particular, this quotient partly restates the wall-time difference. Packing and lower active-cycle rate co-occur. To separate clock effects from duty cycle, graph changes, or order effects would require a controlled frequency intervention that the non-rooted phone could not provide.

## Regenerate the analysis offline

```sh
python -B study_b_part1.py
python -B analyze_campaign_c.py
python -B followup/analyze_followup.py
```

Two interrupted attempts that ran before process control were discarded and are not part of this campaign. The older [Step 0 sampler check](step0_sampler_overhead.json) is exploratory. Use [Issue 2](followup/README.md) for the sampler estimate.
