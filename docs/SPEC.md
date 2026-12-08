# 除雪车作业特征契约与算法规格 (`SPEC`)

## 1. 数据契约与缺失哨兵定义

- **时间字段**：`obs_ts` 与 `infer_ts` 接受 ISO-8601（含 `Z` 或 `+08:00` 时区偏移）及秒级时间戳，统一折算为 UTC 浮点秒后判定 `obs_ts <= infer_ts`。
- **缺失哨兵集合**：数值 `-999`、`-999.0`、`-9999`，字符串 `"N/A"`、`"NULL"`、`"NONE"`、`"ERR"`、`"SENSOR_ERR"`、`"OFFLINE"`、`"-"`、`""`，以及 `NaN` / `±Inf`。
- **跨代单位换算**：
  - 撒布量：`salt_rate_gm2 = (salt_spread_val * 1000.0) / (1000.0 * lane_width_m)`（即 `kg/km` 除以 `lane_width_m`）；`g/m2` 原值保留。
  - 冰膜厚度：`ice_film_mm = ice_thickness_val * 10.0`（当 `ice_unit == "cm"`）；`mm` 原值保留。
- **推荐分箱车型无关不变式**：换算到共同物理单位后，送入推荐的 `salt_bin` / `ice_bin` 一律用**当前生效契约的目标代际边**（`target_generation` 的 `salt_rate_gm2` / `ice_film_mm` 边）对换算值直接做等频分箱；不得再经上报车型源代际边的分位投影间接落箱。因此同一换算值无论来自 `v1` 老车（`kg/km`、`cm`）还是 `v3` 新车（`g/m2`、`mm`），分箱严格相同。源代际分位仅保留为 `source_quantile_position_*` 诊断字段。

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
- **特征帧段级证据加权与气象参与**（`frame_weighting`，供推荐比较新老车路段）：
  - 风险对数几率保持为规范物理特征的函数：$p_i = 0.45\,\text{ice\_film\_mm}_i + 0.08\,\max(0,-T^{road}_i)$，与探头是否缺测无关（缺测时冰厚取桥接层确定性名义值并带 `ice_missing=True`）。
  - 证据可靠度 $r_i$：实测冰膜探头 $r_i = 1$；冰膜缺测段 $r_i = r_{floor} + (r_{cap}-r_{floor})\,s^{wx}_i$，其中 $r_{cap}<1$（默认 `0.35`/`0.80`），气象证据分 $s^{wx}$ 由气象校准置信度与冷度严重度融合：$c_i=\mathrm{clip}((T_{ref}-T^{road}_i)/S,0,1)$，$s^{wx}=\mathrm{clip}((w_c\,\mathrm{conf}_i+w_t\,c_i)/(w_c+w_t),0,1)$（默认 $w_c=0.6,w_t=0.4,S=30°C,T_{ref}=0°C$）。冷且气象源高置信（实时/临近站）时 $r_i$ 趋近上限，保证最冷断暗冰风险仍被推荐听见；低置信季节基线时趋近下限。
  - 可靠度折入打包器 logit：$\tilde p_i = p_i + T\ln r_i$（$T$ 为契约温度缩放），打包 Softmax 权重即 $w_i \propto r_i e^{p_i/T}$。
  - **缺测优先序不变式**：同批两段路况（`road_temp_c`/气象置信）与厚度数值相同时 $p_i=p_j$，故 $w_{missing}/w_{measured}=r_{missing}<1$——缺测段权重严格低于实测段；缺测段不整段屏蔽（避免漏掉暗冰），其气象派生冰风险代理 `weather_ice_risk_mm` 仅作决策诊断，不覆盖实测特征值。
- **台账幂等与恢复重算**：
  - 特征帧内容指纹为 $\mathrm{SHA256}(\{\text{infer\_ts},\text{route\_batches},\text{stations},\text{contract\_version},\text{contract\_hash}\})$；每批台账幂等键为 `FEATURE_FRAME_BUILT:<fingerprint>:<dispatch_id>:<corridor_id>`。台账表对 `idempotency_key` 建部分唯一索引（NULL 不冲突），同帧重试返回原链条目且不新增哈希链链接。
  - 探头恢复触发的重算使用独立事件类型 `ICE_PROBE_RECOVERY_RECOMPUTE` 与独立键命名空间（追加 `reason` 与恢复段集合摘要），必须另记一条链；该重算自身的重试同样幂等。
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
| `ICE_PROBE_MISSING_WEIGHT_DISCOUNTED` | `feat_pipeline` / `frame_weighting` | 冰膜探头缺测，路段保留入帧但证据可靠度按气象调节并严格低于实测段 |
| `WEATHER_PARTICIPATED_SEGMENT_WEIGHT` | `feat_pipeline` / `frame_weighting` | 缺测段权重已融合气象置信度与冷度严重度 |
| `ICE_PROBE_RECOVERY_RECOMPUTE` | `winter_feat_audit`（事件类型） | 冰膜探头恢复后的重算帧，以独立台账事件另记，重试按幂等键去重 |
