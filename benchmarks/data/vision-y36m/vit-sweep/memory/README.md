# Tiny ViT 实际设备显存峰值与 Batch 128 验证（vivo Y36m / Mali-G57 MC2）

本目录记录了在 vivo Y36m（Mali-G57 MC2，Android 13，无 root）上构建独立 Vulkan 内存诊断 worker、交叉验证 Tiny ViT（`mixed`）在 batch 16/32/64 下的真实设备内存峰值、拟合线性增长模型并与 799.5 KiB/图理论激活值对比，以及据此验证并完成 batch 128 正式吞吐扫描的完整结果。

---

## 1. 独立诊断构建与四种交叉验证方法

- **诊断构建**：[`build_memory_diagnostic.py`](build_memory_diagnostic.py) 在不改动 `pjrt/` 发布代码的前提下，临时修补 `build/iree-3.11-src/runtime/src/iree/hal/drivers/vulkan/native_allocator.cc`（编译后立即还原），将诊断包输出至独立的 `build/vit-memory/diag-pjrt/`：
  1. **修复 HAL 释放统计（`HAL_fixed`）**：在 `native_buffer` 释放回调中通过 `mali_audit_hal_free` 调用 `iree_hal_allocator_statistics_record_free`，修复原有 `device_bytes_peak` 漏扣释放的问题。
  2. **独立 Vulkan 账本（`VK_ledger`）**：在 `vkBindBufferMemory` 成功后累加 `VkMemoryRequirements.size`，在 `native_buffer_release` 中扣除，退出时输出 `MALI_VK_LEDGER`；同时支持 `MALI_AUDIT_MEMORY=trace` 逐笔输出 `MALI_VK_ALLOC`/`MALI_VK_FREE`，由 Python 重放验证两者完全一致且退出时 `live_bytes == 0`。
- **外部交叉验证（不依赖 IREE，[`memory_trial.py`](memory_trial.py)）**：
  3. **`/proc/<worker_pid>/smaps`（`smaps_mali`）**：训练全程以 ~5 ms 间隔轮询 `/dev/mali` 映射的 `Size:` 总和峰值（注意该设备上 `/dev/mali` 的 `Rss:` 为 0，物理设备映射大小体现在 `Size:` 与 `GL mtrack`）。
  4. **`dumpsys meminfo <worker_pid>`（`dumpsys_gfx`）**：训练全程持续轮询抓取 `Graphics` / `GL mtrack`（PSS/RSS）峰值。

---

## 2. Batch 16、32、64（24 步，`mixed`）实测峰值与逐字节分解

数据源：[`peaks_24steps.json`](peaks_24steps.json)、[`summary.json`](summary.json)、[`raw/`](raw/)

| Batch | `HAL_fixed` (MiB) | `VK_ledger` (MiB) | `smaps_mali` (MiB) | `dumpsys_gfx` (MiB) | 编译器 `transient` (MiB) | 24 步输入 (MiB) | 24 步输出保留 (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | **40.66** (42,634,500 B) | **40.66** (42,634,500 B) | **43.96** | **44.22** | 20.10 (21,078,272 B) | 1.13 (1,181,184 B) | 19.43 (20,375,040 B) |
| 32 | **57.89** (60,703,492 B) | **57.89** (60,703,492 B) | **61.28** | **61.59** | 36.21 (37,966,080 B) | 2.25 (2,362,368 B) | 19.43 (20,375,040 B) |
| 64 | **94.94** (99,554,564 B) | **94.94** (99,554,564 B) | **98.52** | **98.90** | 71.01 (74,454,784 B) | 4.51 (4,724,736 B) | 19.43 (20,375,040 B) |

- **交叉验证结论**：
  - `HAL_fixed` 与 `VK_ledger`（及 `MALI_VK_ALLOC`/`FREE` 重放）**逐字节一致**，且所有 `alloc_count == free_count`（226 / 250 / 250），退出时 `live_bytes == 0`，证明原报告中 546–1,822 MiB 纯属未扣减释放的累计计数假象。
  - `smaps_mali` 与 `dumpsys_gfx` 与 `VK_ledger` 高度吻合，仅稳定高出 **3.30–3.58 MiB**（`smaps`）和 **3.56–3.96 MiB**（`dumpsys`），反映 Vulkan 着色器模块/描述符/驱动内核缓冲等 IREE HAL 分配器统计之外的 GPU 内存。
- **峰值精确构成**：逐事件追踪显示，三组峰值精确等于：
  `HAL_peak = !stream.resource<transient> + 24 × (batch × 3076 B 输入) + 24 × 848,960 B 输出缓冲 + 4 B 常量`（误差 0 字节）。

### 线性拟合（`peak = fixed + slope × batch`）与 799.5 KiB/图 对比

数据源：[`summary.json`](summary.json)

| 统计口径 | `fixed` (MiB) | `slope` (KiB/图) | `slope` (MiB/图) | `R²` | 预测 b128 `mixed` (MiB) |
|---|---:|---:|---:|---:|---:|
| `HAL_fixed` / `VK_ledger` | **22.134** | **1,161.98** | 1.1348 | 0.9997 | **167.38** |
| `smaps_mali` | **25.340** | **1,167.89** | 1.1405 | 0.9997 | **171.33** |
| `dumpsys_graphics` | **25.566** | **1,170.36** | 1.1429 | 0.9997 | **171.86** |
| 仅编译器 `transient` | 2.703 | **1,089.89** | 1.0643 | 0.9996 | 138.94 |
| 仅 24 步预加载输入 | 0.000 | **72.09** | 0.0704 | 1.0000 | 9.01 |

**与理论 799.5 KiB/图 的差距来源（总斜率 `1,161.98 KiB/图` 比理论高 `+362.48 KiB/图`，固定项 `22.134 MiB`）**：
1. **编译器静态 `transient` 临时区多出 `+290.39 KiB/图`（`1,089.89` vs `799.5 KiB/图`，+36.3%）**：799.5 KiB/图仅估算反向传播需保存的激活张量；而 `stream.resource.alloca <transient>` 必须容纳整步前向+反向+动量更新瞬时峰值，包括矩阵乘输入转换/FP32 累加缓冲、Softmax/LayerNorm 中间张量、参数梯度，以及 Stream 静态内存规划的生命周期对齐与块填充。
2. **24 批预加载输入缓冲占 `+72.09 KiB/图`**：`24 × (3,072 B uint8 图像 + 4 B int32 标签) = 73,824 B/图 = 72.09 KiB/图`。
3. **固定截距 `22.134 MiB` 的来源**：其中 **19.431 MiB**（`24 × 848,960 B`）来自训练循环中 `trajectory.append(loss)` 持有了每一步输出缓冲 `(params, momentum, loss)` 的 `loss` 标量视图（`424,448 + 424,448 + 4` 字节对齐到 `848,960 B`），使 24 份状态输出缓冲同时驻留至训练结束 `jax.device_get`；其余 **2.703 MiB** 为 `transient` 线性拟合中与 batch 无关的固定开销（权重/归约/常量缓冲规划截距）。

---

## 3. Batch 128 容量预测与正式第 6 轮协议结果

数据源：[`batch128.json`](batch128.json)、[`summary.json`](summary.json)

### 3.1 Batch 128 实测内存（24 步）
- **能否放下**：**完全可以**（手机 `MemAvailable` ~3,000+ MiB，预测仅需 ~167–172 MiB）。
- **`mali-mixed`（24 步）**：`HAL_fixed = VK_ledger = 169.45 MiB`（177,681,156 B = `141.01 MiB` transient + `9.01 MiB` 输入 + `19.43 MiB` 输出 + 4 B），仅高出预测值 `167.38 MiB` 约 `1.2%`；`smaps_mali = 172.96 MiB`（预测 171.33 MiB）；`dumpsys_gfx = 173.49 MiB`（预测 171.86 MiB）。
- **`mali-fp32`（24 步）**：`HAL_fixed = VK_ledger = 206.41 MiB`（216,436,740 B，其中 transient `177.97 MiB` = 186,612,224 B），`smaps_mali = 209.71 MiB`，`dumpsys_gfx = 210.33 MiB`。

### 3.2 Batch 128 正式吞吐与数值验证（使用发布版 `pjrt/`，`steps=55`，冷却 20s / 起始 <= 38 °C）
- **24 步数值检查**：`mali-fp32` 与 `mali-mixed` 均通过相对 `cpu-fp32` 与同精度 CPU 的容差检查（`mali-mixed` vs `cpu-fp32` 最大 loss 差 `0.000226`、权重相对 L2 `1.97e-5`）。
- **CPU 最快配置选择**：24 步探测下 `cpu-mixed`（151.13 img/s）略快于 `cpu-fp32`（148.69 img/s），故选用 `cpu-mixed` 作为最快 CPU 基线。
- **3 次重复正式计时（`steps=55`，共 7,040 张图/次，计时窗均 >= 15.68 s）**：

| 配置 | 3 次实测吞吐 (img/s) | 3 次计时窗 (s) | 中位吞吐 (img/s) | 相对最快 CPU |
|---|---|---|---:|---:|
| `mali-mixed` | 446.17, 447.75, 448.89 | 15.779, 15.723, 15.683 | **447.75** | **2.952×** |
| `mali-fp32` | 370.82, 372.35, 370.88 | 18.985, 18.907, 18.982 | **370.88** | **2.445×** |
| `cpu-mixed` | 147.17, 151.66, 152.11 | 47.835, 46.419, 46.282 | **151.66** | 1.000× |
| `cpu-fp32` b8 对照 (`steps=180`) | 63.30, 62.84, 64.23 | 22.749, 22.914, 22.420 | **63.30** | 极差占中位 2.19% |

---

## 未解释清单

1. **驱动层 ~3.3–4.0 MiB 差值细分**：`smaps_mali` 与 `dumpsys_gfx` 始终比 `VK_ledger` 高出 `3.30–3.58 MiB`（`smaps`）及 `3.56–3.96 MiB`（`dumpsys`），在 batch 128 增至 `3.51 / 4.04 MiB`（mixed）与 `3.30 / 3.92 MiB`（fp32）。其中 Vulkan 着色器代码、描述符池、命令缓冲与 `mali_kbase` 页表/元数据各占多少，因无内核态 Mali 内存分类接口而未拆解。
2. **Batch 128 低波动与历史 Batch 64 波动的差异**：batch 128 三次 `mali-mixed` 仅波动 0.61%（446.17–448.89 img/s），未像此前 `vit-sweep` batch 64 那样出现 16% 波动，其硬件原因不在本内存实验中测量。

---

## 复现命令与产出文件

```powershell
# 1. 构建独立内存诊断 worker 到 build/vit-memory/diag-pjrt/（不修改 pjrt/）
python -B -u benchmarks/data/vision-y36m/vit-sweep/memory/build_memory_diagnostic.py

# 2. 测量 batch 16/32/64 实际峰值（4 种方法交叉验证）并拟合预测 batch 128
python -B -u benchmarks/data/vision-y36m/vit-sweep/memory/run_memory.py --only peaks

# 3. 验证 batch 128 容量并执行第 6 轮正式协议扫描
python -B -u benchmarks/data/vision-y36m/vit-sweep/memory/run_memory.py --only b128

# 4. 生成完整拆解、拟合与汇总 summary.json
python -B benchmarks/data/vision-y36m/vit-sweep/memory/analyze_memory.py
```

产出文件：[`build_memory_diagnostic.py`](build_memory_diagnostic.py)、[`memory_trial.py`](memory_trial.py)、[`run_memory.py`](run_memory.py)、[`analyze_memory.py`](analyze_memory.py)、[`peaks_24steps.json`](peaks_24steps.json)、[`batch128.json`](batch128.json)、[`summary.json`](summary.json)、[`raw/`](raw/)。
