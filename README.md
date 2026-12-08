> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# snowplow_route_feats

公路除雪车作业推荐特征升版兼容与气象断流基线兜底引擎（Python 3.11 纯标准库）。

## 核心能力

- **时序截断与传感器哨兵隔离 (`plow_stream_guard`)**：按 `obs_ts <= infer_ts` 严格截断未来融雪反馈与事故标签，隔离 `-999`、`SENSOR_ERR`、`NaN`/`Inf` 等缺失读数并保留原始缺失掩码。
- **跨代特征契约桥接 (`salt_schema_bridge`)**：统一 `v1` / `v2` / `v3` 融雪剂撒布量（`kg/km` ↔ `g/m2`）与路面冰膜厚度（`cm` ↔ `mm`）换算与等频分箱；推荐分箱一律按换算后的共同物理值对当前契约目标代际边直接落箱，新老车型采到的同值路段分箱不随车型漂移，支持配置指纹变更自动失效重算。
- **特征帧气象参与证据加权 (`frame_weighting` + `feat_pipeline`)**：冰膜探头损坏的最冷路段不整段屏蔽（保留暗冰风险信号），缺测段以气象置信度与路面冷度调制证据可靠度（上限 `<1`）并折入 Softmax 权重；同批路况与厚度数值相同时，缺测段权重严格低于实测段。特征帧按内容指纹做台账幂等，同帧重试不重复入账；探头恢复重算另记 `ICE_PROBE_RECOVERY_RECOMPUTE` 独立链事件且重算重试同样去重。
- **单趟稳健路段统计 (`corridor_welford_stat`)**：采用 Welford 在线算法计算路段湿度、坡度与高程标准化特征，消除高海拔偏移下的方差相消与零方差除零异常。
- **气象断流三级兜底与畸变拒判 (`wx_outage_fallback`)**：实时桩号站 → 临近桩号站（含海拔气温直减率修正）→ 路段季节基线三级切换，结合温度缩放校准与自由能分布外检测拒判畸变传感器读数。
- **批不变性动态掩码打包 (`plow_batch_packer`)**：支持变长除雪路段批打包，保证 `batch=1` 与 `batch=N` 拼批推理特征误差 `< 1e-6`。
- **契约版本库与广播失效 (`plow_contract_vault`)**：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁管理特征契约升降版，发布前执行算子 DAG 环检测，并按 `config_hash` 广播失效下游缓存。
- **凭证台账与离线核验 (`winter_feat_audit` / `plow_leak_probe`)**：维护防篡改 SHA-256 哈希链审计台账（`os.replace` 原子落盘），并提供未来穿越反事实检查、PSI 漂移与空切片安全评测。

## 快速运行

```bash
# 运行全量单元测试（零第三方依赖）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行标准演示与脏数据退化场景
PYTHONPATH=src python3 -m snowplow_route_feats.cli demo
PYTHONPATH=src python3 -m snowplow_route_feats.cli degraded

# 启动 HTTP 服务（默认 0.0.0.0:8000）
PYTHONPATH=src python3 -m snowplow_route_feats.cli serve --host 0.0.0.0 --port 8000
```

## 目录结构

- `src/snowplow_route_feats/`：顶层编排（`feat_pipeline` 特征帧接口）、段级气象证据加权（`frame_weighting`）、SQLite WAL 连接管理、HTTP API 与 CLI 入口
- `src/snowplow_route_feats/<module>/`：8 个独立业务子包（各含 `__init__.py`、`contracts.py`、`service.py`）
- `configs/`：除雪特征策略配置与路段季节气象基线
- `sample_data/`：含时间穿越、传感器断流、空切片的样例数据集
- `docs/`：`DESIGN.md` 与 `SPEC.md`
- `tests/`：8 个模块单测与端到端集成测试
