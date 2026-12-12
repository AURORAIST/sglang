# 多租户网关调研与决策（供后续调用）

本目录沉淀"多租户记忆服务 / 网关 namespace 隔离"的调研结论与项目决策，供后续会话直接接续，不必重新调研。

## 一句话核心结论

**离线 trace 训练 / 回放 / 评测不需要多租户网关**——引擎原生 `session_id` 已提供会话隔离。只有要把 MemT 做成"多个互不信任客户共用的在线服务"时，才需要网关（认证派生 tenant + namespace 结构隔离 + 配额计费）。当前优先做 **trace 回放器**，网关暂缓。

## 文档清单

| 文件 | 内容 | 何时读 |
|---|---|---|
| `MEMORY_SERVICE_MULTITENANCY.md` | Mem0 / Zep / LangGraph / Letta 的多租户与记忆隔离实现 | 需要选型记忆隔离范式时 |
| `GATEWAY_NAMESPACE_ISOLATION.md` | 网关层 namespace 隔离（silo/pool/bridge、LiteLLM、Kong/Envoy、向量库、RLS） | 真正要做在线多租户网关时 |
| `DECISION_AND_NEXT_STEPS.md` | 本项目决策、当前进度、trace 回放器设计要点、网关启用条件 | **每次接续先读这份** |

## 当前项目进度速览

- 已拆包：`packages/memt-core`（协议/HF/Snapshot identity，零重依赖）、`packages/memt-client`（NativeClient、MemTSession、ChatFormat、Parser、CLI）。
- 已加配置对象：`memt_client.config.ClientConfig` / `SessionConfig`，可序列化（`to_dict/from_dict/to_json/from_json`），显式参数优先。
- 独立测试：**118 passed**（core 95 + client 23），干净环境无 `sglang/torch/transformers`。
- 权重已下载完整：`/home/lxy/infra/1211/models/MemT-1.0-Nano`（67 GiB，28 个 safetensors 全部校验通过）。
- 真实 MemT 集成测试（test/memt，9 用例）**未跑**：需 GPU 空闲 + 给 conftest 加 TP 开关。

## 下一步

见 `DECISION_AND_NEXT_STEPS.md`：优先实现 trace 回放器（基于 memt-client + SessionConfig）。

调研时效：以下结论基于 2026-12 的公开官方文档，超过 6 个月请复核来源链接。
