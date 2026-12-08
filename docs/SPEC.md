# 除雪车作业特征契约与算法规格 (`SPEC`)

## 1. 数据契约与缺失哨兵定义

- **时间字段**：`obs_ts` 与 `infer_ts` 接受 ISO-8601（含 `Z` 或 `+08:00` 时区偏移）及秒级时间戳，统一折算为 UTC 浮点秒后判定 `obs_ts <= infer_ts`。
- **缺失哨兵集合**：数值 `-999`、`-999.0`、`-9999`，字符串 `"N/A"`、`"NULL"`、`"NONE"`、`"ERR"`、`"SENSOR_ERR"`、`"OFFLINE"`、`"-"`、`""`，以及 `NaN` / `±Inf`。
- **跨代单位换算**：
  - 撒布量：`salt_rate_gm2 = (salt_spread_val * 1000.0) / (1000.0 * lane_width_m)`（即 `kg/km` 除以 `lane_width_m`）；`g/m2` 原值保留。
  - 冰膜厚度：`ice_film_mm = ice_thickness_val * 10.0`（当 `ice_unit == "cm"`）；`mm` 原值保留。

## 2. 核心数学公式与数值容限

- **单趟 Welford 方差**：
  - 第 `n` 条有效样本更新：`delta = x - mean_{n-1}`，`mean_n = mean_{n-1} + delta / n`，`M2_n = M2_{n-1} + delta * (x - mean_n)`。
  - 总体方差：`var = M2_n / n`；标准化：`z = (x - mean_n) / sqrt(var + eps)`，当 `var <= 1e-12` 时固定输出 `z = 0.0` 并附带 `ZERO_VARIANCE_CHANNEL`。
  - 相对 `decimal.Decimal` 高精度参考实现绝对误差 `< 1e-9`。
- **气象 OOD 能量评分与温度缩放校准**：
  - 多维标准化距离平方和：$E(w) = \sum_{k} \left(\frac{w_k - \mu_k}{\sigma_k}\right)^2$。
  - 温度缩放置信度：$p = \sigma\left(\frac{\text{logit}}{T}\right)$，要求 $T > 0$。
  - 物理越界或 $E(w) > E_{\text{threshold}}$ 直接拒判当前站点并切换至下一级兜底源。
- **批不变性动态掩码打包**：
  - 设样本 $b$ 的第 $t$ 个路段有效掩码为 $m_{b,t} \in \{0, 1\}$，则掩码均值与掩码 Softmax 仅在 $m_{b,t} = 1$ 上归约；全掩码行输出零向量并标记 `ALL_MASKED_ROUTE`。
  - 容限：`max |y_batch1 - y_batchN| < 1e-6`。
- **PSI 漂移指标**：
  - $\text{PSI} = \sum_i (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right)$，分箱比例均以 $\epsilon = 10^{-6}$ 下界平滑；空输入返回状态码 `EMPTY_EVAL_SLICE`。

## 3. 退化与异常原因码

| 原因码 | 触发模块 | 含义 |
|---|---|---|
| `FUTURE_MELT_FEEDBACK_LEAK` | `plow_stream_guard` | 记录 `obs_ts > infer_ts` 或含未到期的融雪反馈字段 |
| `SENSOR_SENTINEL_ISOLATED` | `plow_stream_guard` | 检测到缺失哨兵或非有限数值，已转入缺失掩码 |
| `ZERO_VARIANCE_CHANNEL` | `corridor_welford_stat` | 路段特征方差为零，标准化输出安全归零 |
| `WX_TIER2_NEIGHBOR_FALLBACK` | `wx_outage_fallback` | 主站超时/离线，已切换至同路段临近桩号站 |
| `WX_TIER3_BASELINE_FALLBACK` | `wx_outage_fallback` | 主站与临近站均不可用，切换至路段季节历史基线 |
| `OOD_WX_READING_REJECTED` | `wx_outage_fallback` | 站点读数物理越界或能量分超阈，已触发拒判降级 |
| `ALL_MASKED_ROUTE` | `plow_batch_packer` | 调度路线无有效路段，已返回安全零向量 |
| `CONTRACT_DAG_CYCLE` | `plow_contract_vault` | 提交的算子依赖图存在环路或自引用 |
| `STALE_CONTRACT_VERSION` | `plow_contract_vault` | 并发提交携带过期版本号，乐观锁已拒绝 |
| `EMPTY_EVAL_SLICE` | `plow_leak_probe` | 离线评估切片为空，跳过除零并输出空集结论 |
