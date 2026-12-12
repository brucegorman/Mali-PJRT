# Campaign C follow-up

See [FINAL_TABLE.md](../FINAL_TABLE.md) for the paper's rates, both anomaly policies and provenance.

## 1. 手机状态核查、USB 断连与恢复记录

数据源：[`../device_state_control.json`](../device_state_control.json)、[`issue1_cpu_results.json`](issue1_cpu_results.json)、[`issue2_sampler_abba_results.json`](issue2_sampler_abba_results.json)

| 阶段 | UTC 时间 | 设备与状态检查结果 |
|---|---|---|
| **问题 1 起点与完成** | `2026-12-10T22:11:33Z` – `2026-12-11T06:31:28Z` | `10KE3K00X900000` 在线，`airplane_mode_on=1`（未改动），`mScreenState=OFF`，`NO_RESIDUAL_PROCS`。中间在 `r2` 尾部发生 1 次 `adb` 暂断（`rc=255`），通过 `--resume` 断点续跑完成全部 72 次常规试次与 6 次异常重跑。 |
| **问题 2 断连前区间** | `~2026-12-11T06:32Z` – `2026-12-11T07:57:30Z` | 完成 `batch=2` 全部 5 组 ABBA（20 次）以及 `batch=16` 前 13 次（`p1i1` 至 `p4i1`，最后完成文件 `issue2-vit-b16-s225-sampler_off-p4i1.json` 写入于 `2026-12-11T07:57:30Z`）。 |
| **USB 断连故障** | `2026-12-11T07:57Z` 后（任务于 `15:38:06Z` 超时退出） | 运行 `issue2-vit-b16-s225-sampler_on-p4i2` 前的 `adb shell -T dumpsys thermalservice` 返回 `error: closed`；`adb wait-for-device` 60 秒超时；`adb devices` 为空，Windows PnP 查询 `VID_2D95` 显示 `Present = False`。 |
| **重连恢复与核查** | `2026-12-11T20:21:18Z` – `2026-12-11T20:21:42Z` | 手机重新连接后核查：`uptime 5 days, 46 min`（**手机未重启**），`airplane_mode_on=1`（保持开启未改动），`mState=OFF` / `mScreenState=OFF`，`NO_RESIDUAL_PROCS`，`Thermal Status: 0`，HAL 当前温度 `CPU = GPU = 25.72 °C`（`BATTERY = 23.60 °C`），`level: 100`、`status: 5`（USB 供电），`/data/local/tmp/jax-mali-vision-run.6d4iIJ/` 完整存在。 |
| **问题 2 续跑与结束核查** | `2026-12-11T20:22:56Z` – `2026-12-11T20:55:47Z` | 用 `run_issue2_sampler.py --abba-pairs 5 --resume` 完成 `b16` 剩余 7 次（`20:22:56Z`–`20:29:30Z`）与 `b64` 全部 20 次。结束后复查：`NO_RESIDUAL_PROCS`、`airplane_mode_on=1`、`mScreenState=OFF`、`Thermal Status: 0`、HAL `CPU = GPU = 28.91 °C`、`level: 100`、`status: 5`。 |

---

## Issue 1: Model-specific CPU baselines

Each CPU setting was repeated three times. The MLP FP32 medians were 43.61 s with default affinity and 66.07 s on the two large cores. Native FP32 ResNet-8 reached 209.60 and 200.59 img/s, respectively. Tiny ViT b64 mixed reached 114.27 img/s with default affinity and 142.68 on two large cores. At b128 the fastest tested CPU was mixed precision with two large and two small cores (148.71 img/s). [Trials](issue1_cpu_results.json) ? [Summary](followup_summary.json)

ViT b64's identically configured CPU mixed median fell from 161.31 in Main to 142.68 img/s in Issue 1 (11.55%). The corresponding sampler-on Mali references were 480.12 and 477.54 img/s. The references ran in their own block before the Issue 1 CPU groups. Similar Mali reference rates do not establish CPU stability. [Main data](../main_sweep_results.json) ? [Issue 1 data](issue1_cpu_results.json)

## Issue 2: HWCPipe sampler on versus off

Each batch has five ABBA quartets, ten trials per arm. The paired percentile bootstrap enumerates all 3,125 draws of five intact quartets. Both arms use the same resampled quartets. The ratio compares pooled arm medians; the percent interval is 100 times the ratio interval minus 100. With fixed ABBA ordering, the intervals quantify observed block variability. They do not separately estimate an order effect. [Trials and intervals](issue2_sampler_abba_results.json)

| Batch | Sampler off (img/s) | Sampler on (img/s) | On vs. off (paired 95% CI) |
|---|---:|---:|---:|
| 2 | 62.92 | 63.38 | +0.72% [+0.51%, +1.04%] |
| 16 | 299.49 | 298.81 | -0.23% [-1.01%, +0.61%] |
| 64 | 457.21 | 480.23 | +5.04% [+0.26%, +10.64%] |

At b64 the sampler changes measured throughput; the experiment does not establish how it does so. The acquisition field `effective_gpu_mhz_over_train_s` is an active-cycle rate in million cycles/s, with wall time as its denominator. It includes duty cycle and is not a measured GPU clock. With the sampler off, these counters are unavailable. The b16 USB reconnect bisected quartet 4; the [analysis JSON](followup_summary.json) preserves the pre/post split. The sampler-off contrasts were measured only for these three mixed-precision ViT batches; no correction is extrapolated.

The [anomaly log](../flagged_anomalies.json) and first-attempt files under `raw/` preserve the originals. The same one-retry rule applied, and the final table restores original trials by label for the first-attempt sensitivity.

Regenerate offline with `python -B ../analyze_campaign_c.py` and `python -B analyze_followup.py`.
