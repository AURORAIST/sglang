# MemT × SGLang Agent 文档包

先读 `AGENT_INSTRUCTIONS.md`，再按文件清单执行。

| 文件 | 用途 |
|---|---|
| `AGENT_INSTRUCTIONS.md` | Agent 总执行规则 |
| `docs/FINAL_ARCHITECTURE.md` | 最终架构边界 |
| `docs/REPOSITORY_BOUNDARIES.md` | 两仓库分工 |
| `docs/SGLANG_IMPLEMENTATION_TASKS.md` | SGLang 原生源码修改任务 |
| `docs/MEMT_IMPLEMENTATION_TASKS.md` | MemT 适配和算法解耦任务 |
| `docs/CALL_GRAPHS.md` | 调用链 |
| `docs/MEMORY_PLUGIN_SPEC.md` | Memory 插件接口 |
| `docs/TEST_ACCEPTANCE.md` | 测试验收 |
| `docs/PATCH_AND_COMMIT.md` | Fork、Patch、Submodule 和提交 |
| `docs/SOURCE_AUDIT.md` | 已知事实和待验证项 |

基线：SGLang `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`；MemT `4b08b5d54072b80221f22c912a0d560e02847295`。

这是工程任务书，不是已验证的代码补丁。Agent 必须检查实际 checkout 和分支 HEAD，不能覆盖用户已有修改。

## 附加调研：多租户网关与 trace 方向

`multi_tenant_gateway/`：多租户记忆服务与网关 namespace 隔离调研、项目决策（trace 训练不需要网关）、trace 回放器设计要点。接续该方向先读 `multi_tenant_gateway/DECISION_AND_NEXT_STEPS.md`。

`memory_placement/`：记忆放置的统一成本模型与在线策略研究设计（KV / 检索 / LoRA / 基座四层选型、ski-rental 拐点、双时间尺度、竞争比、每租户账本、数据集贡献）。接续该方向先读 `memory_placement/PLACEMENT_COST_MODEL.md`。

`residency_slot_policy.md`：已移植的 MemT GPU 槽位懒分配 + DRAM 驻留 + 空闲驱逐，以及 `MEMT_SLOT_POLICY=lazy|baseline` 超参数开关。
