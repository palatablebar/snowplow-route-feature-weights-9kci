# 公路除雪车作业推荐特征升版兼容与气象断流基线兜底 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（在线与准在线除雪调度特征工程）
- 工程定位：面向高速养护站除雪车调度推荐的特征计算与治理服务，基于 Python 3.11 纯标准库提供时序防穿越、跨代契约桥接、气象三级兜底、SQLite WAL 版本库与批不变打包能力。
- 目标场景：高速养护站调度系统与离线特征评估作业在多代除雪车传感器协议并存、路侧气象站断流或读数异常时，产出可追溯、无未来信息泄露的标准化特征帧。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `plow_stream_guard` | 时区归一、`obs_ts <= infer_ts` 截断与缺失哨兵隔离 | `POST /api/stream/guard` | `src/snowplow_route_feats/plow_stream_guard/service.py` | `tests/test_plow_stream_guard.py` |
| `salt_schema_bridge` | 多代撒布量与冰膜厚度单位换算及等频分箱桥接 | `POST /api/schema/bridge` | `src/snowplow_route_feats/salt_schema_bridge/service.py` | `tests/test_salt_schema_bridge.py` |
| `corridor_welford_stat` | 单趟 Welford 湿度/坡度/高程统计与零方差防护 | `POST /api/corridor/welford` | `src/snowplow_route_feats/corridor_welford_stat/service.py` | `tests/test_corridor_welford_stat.py` |
| `wx_outage_fallback` | 气象断流三级切换与分布外畸变读数拒判 | `POST /api/weather/resolve` | `src/snowplow_route_feats/wx_outage_fallback/service.py` | `tests/test_wx_outage_fallback.py` |
| `plow_batch_packer` | 变长路线动态掩码打包与批不变性特征归约 | `POST /api/batch/pack` | `src/snowplow_route_feats/plow_batch_packer/service.py` | `tests/test_plow_batch_packer.py` |
| `plow_contract_vault` | 契约升降版、算子 DAG 环检、WAL 乐观锁与哈希广播失效 | `POST /api/contracts/publish` | `src/snowplow_route_feats/plow_contract_vault/service.py` | `tests/test_plow_contract_vault.py` |
| `winter_feat_audit` | 哈希链凭证台账维护与原子 `os.replace` 快照导出 | `POST /api/audit/export` | `src/snowplow_route_feats/winter_feat_audit/service.py` | `tests/test_winter_feat_audit.py` |
| `plow_leak_probe` | 时间穿越反事实核验、PSI 漂移与空切片安全评测 | `POST /api/probe/evaluate` | `src/snowplow_route_feats/plow_leak_probe/service.py` | `tests/test_plow_leak_probe.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 遥测包混入 `obs_ts > infer_ts` 未来融雪反馈 | 训练与线上特征分布失真、未来标签泄漏 | 严格按 UTC 时间戳执行 `obs_ts <= infer_ts` 截断并剥离未来回执字段 | `src/snowplow_route_feats/plow_stream_guard/service.py` | `tests/test_plow_stream_guard.py::TestPlowStreamGuard::test_strict_cutoff_blocks_future_melt_feedback` |
| 高海拔路段偏移叠加零方差平直路段 | 朴素平方和均值差产生负方差或除零崩溃 | 采用单趟 Welford 在线算法并将 `eps` 置于开方内，零方差通道显式归零并带诊断码 | `src/snowplow_route_feats/corridor_welford_stat/service.py` | `tests/test_corridor_welford_stat.py::TestCorridorWelfordStat::test_high_offset_and_zero_variance_stability` |
| 路侧气象站在线但上报高温或超限湿度畸变读数 | 异常数值直接进入特征导致除雪优先级误判 | 先执行物理上下界与自由能阈值检测，拒判畸变站点并自动回退临近桩号站或季节基线 | `src/snowplow_route_feats/wx_outage_fallback/service.py` | `tests/test_wx_outage_fallback.py::TestWxOutageFallback::test_ood_weather_reading_rejected_and_falls_back` |
| 长短不一的多条调度路段动态拼批打包 | 填充槽数值渗入均值或 Softmax 改变单条结果 | 每层计算严格受有效性掩码约束，锁定单条路由统计量保证拼批误差 `< 1e-6` | `src/snowplow_route_feats/plow_batch_packer/service.py` | `tests/test_plow_batch_packer.py::TestPlowBatchPacker::test_batch_invariance_under_extreme_padding` |
| 多客户端并发提交契约版本或算子依赖成环 | 拓扑排序死循环或陈旧版本覆盖新契约 | 写入前执行 DFS 环检测并在 SQLite WAL `BEGIN IMMEDIATE` 中校核单调版本号，换版同步广播新 `config_hash` | `src/snowplow_route_feats/plow_contract_vault/service.py` | `tests/test_plow_contract_vault.py::TestPlowContractVault::test_optimistic_lock_and_cycle_rejection` |
| 离线核验遇到无正样本或零样本空切片 | 归一化或 PSI 计算出现 `0/0` 异常中断 | 对空切片、零样本桶返回显式 `EMPTY_EVAL_SLICE` 状态码并用平滑下界防止除零 | `src/snowplow_route_feats/plow_leak_probe/service.py` | `tests/test_plow_leak_probe.py::TestPlowLeakProbe::test_empty_eval_slice_safe_handling` |

## 4. 核心一致性与工程不变式
- **时间截断与反事实不变式**：对同一 `infer_ts` 任意增删或篡改 `obs_ts > infer_ts` 的历史流记录，输出特征帧与统计量保持逐字段完全一致。
- **契约换版传播一致性**：`plow_contract_vault` 每次成功发布或回滚均递增版本号并生成新 `config_hash`，同步清理 `salt_schema_bridge`、`wx_outage_fallback`、`winter_feat_audit` 的旧版缓存投影。
- **批不变性与账本完整性**：动态拼批推理结果相对单条独立计算的误差严格小于 `1e-6`；审计台账 SHA-256 链校验通过且导出使用同目录临时文件与 `os.replace`。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，无第三方运行时包或外部在线服务依赖。
- 已知非目标范围：不包含车载嵌入式传感器硬件驱动协议解析及三维气象数值预报网格计算。
