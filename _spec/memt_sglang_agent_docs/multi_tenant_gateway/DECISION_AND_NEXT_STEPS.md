# 项目决策与下一步（接续先读这份）

## 一、核心决策：trace 训练不需要多租户网关

**结论：离线 trace 训练 / 回放 / 评测不需要多租户网关。**

网关为**生产在线服务**准备，解决：多个互不信任租户共享服务的数据隔离（安全边界）、配额、限流、计费、审计。
trace 回放是**受信、离线**环境：GPU 与数据都是自己的，没有不可信租户；trace 里的"多用户/多会话"是数据里的**逻辑角色**，不是安全边界。真正需要的是"会话之间不串味"，而这由 MemT 引擎原生 `session_id` 保证（每 session 独立 KV、矩阵记忆、事务；集成测试 T7 专门验证两个 session 不共享状态）。

| 场景 | 需要网关 | 原因 |
|---|---|---|
| 离线 trace 回放/训练/评测 | 否 | 受信环境，引擎 session 隔离已够 |
| 本地模拟多用户行为 | 否 | 每用户分配不同 session id 即可 |
| 跨会话长期记忆 | 否 | source session 克隆或 Snapshot 导入 |
| 对外开放的多客户在线服务 | **是** | 此时才有不可信租户、配额、计费诉求 |

**因此：网关暂缓，优先做 trace 回放器。** 网关调研保留在本目录，未来上生产可直接取用。

## 二、当前项目进度

- 拆包完成：`packages/memt-core`、`packages/memt-client`。
- 配置对象：`memt_client.config.ClientConfig`（连接：base_url/api_key/timeout）、`SessionConfig`（会话与生成默认：session/system_prompt/tools/state/memory_read/enable_memory/enable_thinking/max_new_tokens/sampling/return_dict），均可 `to_dict/from_dict/to_json/from_json`，显式参数优先。
- 测试：`/home/lxy/infra/1211/.venvs/memt-independent/bin/python -m pytest -q packages/memt-core/tests packages/memt-client/tests` → **118 passed**。
- 权重完整：`/home/lxy/infra/1211/models/MemT-1.0-Nano`。
- 真实集成测试未跑（GPU 被另一用户占用约 45GB/卡，单卡无法加载 65GiB 权重；conftest 需加 `--tp-size` 开关）。

## 三、trace 回放器设计要点（下一步实现）

目标：用 trace 数据集驱动 MemT 多轮读写记忆，产出训练/评测样本与指标。

1. **数据 schema**：复用 SGLang `sglang/benchmark/datasets/agentic_trace.py` 的 `agentic-trace` 格式——一个 conversation 含多个 turn，每 turn 的 `messages` 只存本轮新增的非 assistant 消息，assistant 回复由模型实时生成。
2. **会话映射**：一个 conversation 一个 `MemTSession`；同 conversation 内严格串行，不同 conversation 可并发。多用户模拟 = 按 conversation 分配不同 session id（客户端层即可，无需网关）。
3. **配置注入**：用 `SessionConfig` 统一注入 `enable_memory`、`max_new_tokens`、`system_prompt`、`tools`；`enable_memory=True` 时 `MemTSession.chat()` 在生成完成后自动提交记忆（见 session.py `_finish`）。
4. **消息适配**：trace 的 turn 是消息列表，而 `MemTSession.chat()` 只收字符串。普通 user-only 轮次直接映射；含 tool 消息的 agent trace 必须与实时生成的 pending tool call 匹配后走 `submit_tool_results()`，无法匹配的录制轨迹应显式拒绝，不静默丢弃。
5. **快照与指标**：会话结束导出 Snapshot；记录每轮延迟、token 用量、提交结果、异常与恢复状态；指标按 conversation/用户聚合。
6. **依赖**：回放器只依赖 `memt-client`（轻量），不需要 SGLang benchmark 的重依赖；客户端 `NativeClient.transport` 可注入，便于测试与将来接网关。

## 四、网关启用条件（何时再回到本目录的网关方案）

当且仅当要把 MemT 作为**多客户在线服务**对外开放时：
1. 读 `GATEWAY_NAMESPACE_ISOLATION.md` 第四节，落地 Bridge 结构隔离 + 认证派生 namespace + 网关单点改写 + namespace 级配额。
2. 注意"单一 scoping 层"：网关写入 tenant 后，memt-client/引擎不再叠加 tenant 前缀。
3. 会话记忆与 Snapshot 分开授权，Snapshot 锁定在租户前缀内。

## 五、待办清单

- [ ] 实现 trace 回放器（基于 memt-client + SessionConfig）。
- [ ] 用 trace 回放验证多轮记忆提交与 Snapshot（可先 fake transport，后真实服务）。
- [ ] GPU 空闲后：给 `test/memt/conftest.py` 加 `MEMT_ACCEPTANCE_TP` 开关，跑 9 个真实集成用例。
- [ ] （暂缓）多租户在线服务网关。
