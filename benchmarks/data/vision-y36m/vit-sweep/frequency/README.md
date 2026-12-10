# Tiny ViT 重复测量波动与 GPU 有效频率分析（vivo Y36m / Mali-G57 MC2）

本目录记录了在 vivo Y36m（Mali-G57 MC2，MT6833，Android 13，无 root）上使用 Arm HWCPipe（`libGPUCounters-2.5.1`）读取 `MaliGPUActiveCy`（`GPU_ACTIVE`）、`MaliCoreActiveCy` 与 `MaliEngFMAPipeUtil` 计数器，验证重复测量波动及 `1 KiB` 微基准 `off`/`whole` 差异是否由 GPU 动态调频（DVFS）引起的完整实验。

所有实验均在 `CPU/GPU <= 38 °C`、`Thermal Status: 0`、每次试次前至少冷却 `20 s` 的正式门限下运行，使用未修改的 `pjrt/` 正式 worker（ViT 测试不插任何 Vulkan timestamp）。

---

## 1. 硬件计数器可用性与校准

- **方法**：在 `build/vit-frequency/gpu_freq_sampler` 中编译独立采样器 [`gpu_freq_sampler.cpp`](gpu_freq_sampler.cpp)（链接 `build/arm-gpu-profile/` 已有 `libhwcpipe.a` 与 `libdevice.a`），通过 `CLOCK_BOOTTIME` 与 `sample_now()` 采集每 ~100 ms 增量及起止 `MARK` 精确边界。
- **校准负载**（[`calibration.json`](calibration.json)、[`raw/calib_counters.csv`](raw/calib_counters.csv)）：连续 `jax.lax.fori_loop`（160 次 `2048×1024×1024` FP16→FP32 GEMM，无主机间隙）。
  - `wall_s` = **9.166 s**（74.97 effective GFLOP/s）
  - `gpu_active_cycles` = **8,167,266,238**，`core_active_cycles` = **16,312,448,314**（`core/gpu` = **1.997×**，符合 Mali-G57 MC2 双核满载）
  - 有效 GPU 频率 `gpu_active_cycles / wall_s` = **891.01 MHz**（100 ms bin 中位数 **882.86 MHz**，P90 **918.53 MHz**，最高 **920.13 MHz**）
  - 结论：HWCPipe 可稳定读到 `GPU_ACTIVE` 等周期计数器，推算频率落在 MT6833 Mali-G57 预期范围（~880–957 MHz）内。

---

## 2. ViT 正式测量（无 timestamp）的频率与吞吐关系

定义两个频率指标（来自 [`analyze.py`](analyze.py) 对 [`vit_b64.json`](vit_b64.json) 与 [`vit_b16.json`](vit_b16.json) 及对应 100 ms CSV 的统计）：
- **整窗有效频率 `eff_mhz`** = `ΔGPU_ACTIVE / train_s`（对应 `GPU_ACTIVE 增量 ÷ 计时窗口`）。
- **活跃 bin 中位频率 `active_bin_med_mhz`** = 训练窗口内 100 ms bin（`>= 100 MHz`）的瞬时频率中位数，用以剥离步间主机空隙占比的影响。
- **归一化吞吐** = `img_s × (mean(eff_mhz) / eff_mhz)`，用于衡量按有效频率线性缩放后残余的波动。

### 2.1 Batch 64（`steps=125`，`mixed`，未打包，连续 6 次）

数据源：[`vit_b64.json`](vit_b64.json)、[`summary.json`](summary.json)、[`raw/vit-b64-r*-counters.csv`](raw/)

| Run | `train_s` | 吞吐 (img/s) | `gpu_active_cycles` | `core_active_cycles` | `eff_mhz` (MHz) | `active_bin_med` (MHz) | `fma_util` | GPU 温度 (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | 17.044 | 469.36 | 14,179,970,992 | 26,405,149,433 | 831.94 | 808.53 | 26.39% | 27.52 → 32.31 |
| r2 | 17.816 | 449.03 | 14,901,319,943 | 27,656,762,157 | 836.40 | 816.57 | 25.19% | 27.92 → 32.22 |
| r3 | 17.171 | 465.91 | 14,243,513,686 | 26,502,764,017 | 829.52 | 806.34 | 26.29% | 28.20 → 32.00 |
| r4 | 17.135 | 466.89 | 14,204,382,225 | 26,440,473,162 | 828.99 | 804.05 | 26.35% | 28.59 → 32.08 |
| r5 | 18.083 | 442.41 | 15,079,228,091 | 27,986,647,578 | 833.90 | 802.98 | 24.89% | 28.58 → 33.85 |
| r6 | 17.339 | 461.39 | 14,432,024,195 | 26,842,984,742 | 832.35 | 811.92 | 25.95% | 28.78 → 33.61 |

- **统计汇总**（[`summary.json`](summary.json)）：
  - 原始吞吐：`442.41–469.36 img/s`，极差/最小 = **6.09%**，CV = **2.38%**。
  - `eff_mhz`：`828.99–836.40 MHz`，极差/最小 = **0.89%**，CV = **0.33%**（几乎恒定）。
  - 相关性：Pearson `r(img/s, eff_mhz)` = **-0.770**（`R² = 0.593`，负相关）；`r(img/s, gpu_active_cycles)` = **-0.997**；`r(img/s, active_bin_med)` = **-0.108**；`r(img/s, GPU_temp_after)` = **-0.574**。
  - **归一化结果**：按 `eff_mhz` 归一化后，CV 从 **2.38% 略增至 2.64%**，极差/最小从 **6.09% 增至 6.34%**；按 `active_bin_med` 归一化后 CV 为 **2.53%**（极差/最小 **5.60%**）。
- **机制解释**：batch 64 的频率极稳（`829–836 MHz`，最高 bin 均达到 `933–957 MHz`），**GPU 核频波动不能解释吞吐变化**。相反，较慢的运行（r2, r5）需要 **+5.1% 至 +6.3% 的 `gpu_active_cycles` 与 `core_active_cycles`** 来完成完全相同的 125 步训练，同时 `fma_util` 同比例下降（`26.39% → 24.89%`），说明瓶颈在于**访存停顿/外部内存带宽或总线争用**，而非 GPU 时钟降频。

### 2.2 Batch 16（`steps=225`，`mixed`，未打包，连续 6 次）

数据源：[`vit_b16.json`](vit_b16.json)、[`summary.json`](summary.json)、[`raw/vit-b16-r*-counters.csv`](raw/)

| Run | `train_s` | 吞吐 (img/s) | `gpu_active_cycles` | `core_active_cycles` | `eff_mhz` (MHz) | `active_bin_med` (MHz) | `<500 MHz` bins | GPU 温度 (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | 11.796 | 305.19 | 7,207,131,946 | 12,053,274,800 | 610.98 | 607.80 | 5 / 116 | 29.63 → 33.39 |
| r2 | 11.953 | 301.19 | 7,498,880,816 | 12,508,996,527 | 627.38 | 628.75 | 3 / 118 | 28.76 → 32.67 |
| r3 | 11.958 | 301.06 | 7,355,585,865 | 12,262,163,925 | 615.14 | 621.83 | 4 / 118 | 29.08 → 32.97 |
| r4 | 12.342 | 291.68 | 7,399,501,309 | 12,320,005,834 | 599.51 | 622.32 | 12 / 122 | 29.11 → 32.38 |
| r5 | 11.506 | 312.88 | 7,229,204,620 | 12,104,425,389 | 628.29 | 630.89 | 1 / 114 | 29.42 → 34.81 |
| r6 | 11.901 | 302.49 | 7,322,787,611 | 12,227,148,699 | 615.29 | 615.49 | 0 / 118 | 29.68 → 34.92 |

- **统计汇总**（[`summary.json`](summary.json)）：
  - 原始吞吐：`291.68–312.88 img/s`，极差/最小 = **7.27%**，CV = **2.27%**。
  - `eff_mhz`：`599.51–628.29 MHz`，极差/最小 = **4.80%**，CV = **1.75%**（显著低于 batch 64 的 832 MHz，说明较小负载使 GPU 停留在更低 OPP 档位）。
  - 相关性：`r(img/s, eff_mhz)` = **+0.755**（`R² = 0.570`）；但 `r(img/s, active_bin_med)` = **+0.142**（`R² = 0.020`），`r(img/s, active_bin_p90)` = **+0.618**。
  - **归一化结果**：按 `eff_mhz` 归一化后，CV 从 **2.27% 降至 1.48%**（极差/最小从 **7.27% 降至 4.05%**）；但按 `active_bin_med` 归一化后 CV 为 **2.49%**（无改善）。
- **机制解释**：batch 16 的吞吐与整窗有效频率正相关（`r = +0.755`），主因是慢速运行（如 r4）出现更多 `<500 MHz` 的瞬时低频/空隙区间（12 个 vs r5 的 1 个，拉低了 `eff_mhz`）；但归一化后仍残留 **4.05%（CV 1.48%）** 来自总 `gpu_active_cycles` 自身的变化（`7.21B–7.50B`）。

---

## 3. 1 KiB 微基准（N=400 交错 `off` vs `whole`）

数据源：[`micro_n400.json`](micro_n400.json)（`interval=0ms` 无轮询干扰，每模式 12 次）、[`micro_n400_trace.json`](micro_n400_trace.json) & [`raw/micro_n400_trace_counters.csv`](raw/micro_n400_trace_counters.csv)（2 ms 时间分辨追踪，每模式 4 次）

| 实验与模式 | `wall_ms` 中位数 | `gpu_ms` 中位数 | `gpu_active_cycles` 中位数 | `core_active_cycles` 中位数 | 整窗 `eff_mhz` | GPU 期有效频率 |
|---|---:|---:|---:|---:|---:|---:|
| `micro_n400` `off` (n=12) | **30.859** | — | **2,174,433** | 683,199 | **71.41 MHz** | — |
| `micro_n400` `whole` (n=12) | **12.611** | **2.557** | **1,011,121** | 594,177 | **80.17 MHz** | **395.38 MHz** |
| `micro_trace` `off` (n=4) | 30.355 | — | 2,149,294 | 681,448 | 70.79 MHz | **122.0 MHz**（17.67 ms 活跃跨度） |
| `micro_trace` `whole` (n=4) | 11.806 | 2.554 | 1,011,993 | 594,850 | 85.90 MHz | 最高单 bin 392.09 MHz |

- **关键发现（`off` 变慢伴随三重机制，而非纯核频问题）**：
  1. **活跃期有效频率大幅下降**：2 ms 追踪显示，`whole` 在 `5.77 ms` 主机准备后于单个 `2.55 ms` 突发内完成，`gpu_active_cycles / gpu_ns` 稳定在 **395.38 MHz**（CV=0.13%）；而 `off` 在 `12.29 ms`（`gpu_cy=0`）延迟之后，GPU 活跃跨度拉长到 **17.67 ms**，期间每 2 ms bin 的 `gpu_active_cycles / dt` 中位数仅为 **126.37 MHz**（活跃跨度均速 **122.0 MHz**，最高 bin 218.0 MHz），约比 `whole` 慢 **3.2×**。
  2. **前端/队列活跃周期翻倍**：`off` 的 `gpu_active_cycles`（`2.174M`）是 `whole`（`1.011M`）的 **2.15×**，但 `core_active_cycles` 仅增加 **1.15×**（`683k` vs `594k`），`core/gpu` 比从 `0.588` 降至 `0.314`。说明多出的 ~1.16M 周期主要消耗在 GPU 前端/队列活跃（如指令流切换、空转或同步等待）而非着色器计算。
  3. **因此仅看整窗 `eff_mhz`（71.41 vs 80.17 MHz）会掩盖问题**：`off` 的 `gpu_active_cycles` 膨胀（2.15×）几乎抵消了 wall time 变长（2.45×）对分子/分母的影响；真正反映速度差距的是活跃期速率（**122 MHz vs 395 MHz**）与前置等待（**12.29 ms vs 5.77 ms**）。

---

## 4. 总结：波动能否被频率解释

- **Batch 64**：**不能。** GPU 有效频率在 6 次测量中高度稳定（829.0–836.4 MHz，CV 0.33%），与吞吐呈负相关（`r = -0.770`），按频率归一化后 CV 反而从 **2.38% 升至 2.64%**（极差 6.09% → 6.34%）。慢速样本的直接原因是完成同量计算所需的 `gpu_active_cycles` 与 `core_active_cycles` 增加 ~6%，伴有 FMA 利用率下降。
- **Batch 16**：**部分可解释。** 整窗有效频率（599.5–628.3 MHz）与吞吐正相关（`r = +0.755`，`R² = 0.570`），归一化后 CV 从 **2.27% 降至 1.48%**（极差从 **7.27% 降至 4.05%**），但仍剩 `1.48%` CV（4.05% 极差）来自 `gpu_active_cycles` 本身的变化。
- **1 KiB N=400 (`off` vs `whole`)**：`off` 变慢同时伴随活跃期有效频率降低（~122 MHz vs 395.4 MHz）、`gpu_active_cycles` 翻倍（2.15×）及更长的前置 `gpu_cy=0` 延迟（12.29 ms vs 5.77 ms）。

---

## 未解释清单

1. **Batch 64 周期膨胀的根本硬件/系统原因与历史 16% 极端波动**：本次 6 次实测极差为 6.09%（442.4–469.4 img/s），未复现 `layout-abba.json`（404.4 vs 469.1 img/s，16%）或 `sweep-results.json`（391.5 img/s）中的更低谷值；且由于 MT6833 无 root 无法读取 DRAM/EMI 频率，VINSTR 聚合 L2/外部总线计数器也返回全零（见 [`pjrt/BUGS.md`](../../../../pjrt/BUGS.md)），无法确定 `gpu_active_cycles` +6.3% 与 FMA 利用率下降是源自 DRAM DVFS 还是系统内存争用，也无法排除历史 ~400 img/s 样本曾出现额外的 GPU 降频。
2. **Batch 16 归一化后残余的 4.05%（CV 1.48%）波动**：在无 timestamp 正式测量下，无法将该残余拆分到 GPU 访存停顿与主机的 `vkQueueSubmit`/信号量等待波动。
3. **`off` 模式在 1 KiB 微基准中产生 2.15× `gpu_active_cycles` 与 ~122 MHz 活跃速率的驱动内部机理**：缺失 Vulkan timestamp query pool 为何会导致驱动层前置延迟增加（12.29 ms vs 5.77 ms）且前端活跃周期翻倍、有效频率降为 ~1/3，因缺乏闭源 Mali Vulkan 驱动日志而未定位。

---

## 复现命令与产出文件

```powershell
# 1. 编译 HWCPipe 采样器并运行全部频率验证实验（校准 + ViT b64/b16 各6次 + 1 KiB N=400 交错）
python -B -u benchmarks/data/vision-y36m/vit-sweep/frequency/run_frequency.py --only all

# 2. 汇总统计与相关性分析，生成 summary.json
python -B benchmarks/data/vision-y36m/vit-sweep/frequency/analyze.py
```

产出文件（位于本目录）：
- 源码与脚本：[`gpu_freq_sampler.cpp`](gpu_freq_sampler.cpp)、[`build_sampler.py`](build_sampler.py)、[`calib_device.py`](calib_device.py)、[`vit_freq_trial.py`](vit_freq_trial.py)、[`micro_freq_device.py`](micro_freq_device.py)、[`run_frequency.py`](run_frequency.py)、[`analyze.py`](analyze.py)
- 汇总与原始数据：[`calibration.json`](calibration.json)、[`vit_b64.json`](vit_b64.json)、[`vit_b16.json`](vit_b16.json)、[`micro_n400.json`](micro_n400.json)、[`micro_n400_trace.json`](micro_n400_trace.json)、[`summary.json`](summary.json)、[`raw/`](raw/)
