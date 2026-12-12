# 记忆服务的多租户实现调研

调研对象：Mem0、Zep、Letta(MemGPT)、LangGraph Store/LangMem。
来源分级：Mem0 / Zep / LangGraph 为官方文档（P0），AWS 为权威二手（P1），Cognee 为带立场竞品文（P2）。
时效：2026-12 公开文档。

## 一、两种隔离范式（最重要结论）

### 范式 A：元数据过滤（Metadata Filtering）— Mem0
每条记忆打 `user_id / agent_id / app_id / run_id` 标签，读取用 `filters` 过滤，`app_id` 用于租户/白标隔离。
风险：隔离靠调用方传对 ID，是**逻辑隔离**。官方明确"未提及的实体不受约束"——只传 `user_id` 不强制 `app_id` 为 null；默认抽取路径下 `AND(user_id, agent_id)` 返回空，语义易配错。

### 范式 B：命名空间结构隔离（Namespace Scoping）— Zep、LangGraph Store
数据物理按 namespace 分区，查询被**结构性**限制在分区内。
AWS 对 LangGraph 的总结："Isolation is structural, not a filter you remember to write"。
**结论：MemT 应选范式 B。**

## 二、各系统实现要点

### Mem0（过滤型，API Key→Org/Project）
- 四级作用域：`user_id`（跨会话人设）、`agent_id`（Agent 人设）、`app_id`（应用/租户）、`run_id`（短期会话/工单）。
- 写 `add()` 接受任意组合；读 `search/get_all` 用 `filters`；删 `delete_all` 按作用域清理，支持会话级清理与 GDPR 式删除。
- 认证：API Key 绑定 `org_id + project_id`，`app_id` 是其下逻辑租户。

### Zep / Graphiti（结构型，group_id）
- `group_id` 即 namespace，同组节点/边构成隔离图；搜索传 `group_ids` 限定。
- 官方警告："group_id 必须从认证应用状态派生，不要接受不可信请求里的 namespace；namespace 过滤不能替代授权"。
- 共享图访问用 UserGroup ABAC，default-deny。

### LangGraph Store / LangSmith Agent Server（结构型，最贴近本项目）
- namespace 是字符串 tuple，支持**前缀匹配** + O(1) 精确查键。
- `@auth.on.store` 授权 handler，两种官方模式：
  - **Explicit namespace + deny**：应用代码把 `user_id` 放首位，handler 校验前缀，不匹配 403。
  - **Automatic prefix rewriting**：handler 在请求时把认证身份 prepend 到逻辑 namespace。
- 关键警告："auth 重写 or 应用层 namespace，**二选一，不要双重 scope**"。
- 区分**线程隔离**（对话历史，metadata filter）与 **store 隔离**（长期记忆，namespace 重写），分别配置。

### Letta / MemGPT（共享内存块）
- memory blocks 常驻上下文窗口，可显式 attach 到多 agent 实现**有意共享**；sleep-time agent 后台异步改写。
- 多租户更靠 org/项目边界，隔离非主打（证据强度低于上述三家）。

## 三、对比表

| 系统 | 隔离范式 | 隔离键 | 认证→租户 | 跨租户共享 | 删除/清理 |
|---|---|---|---|---|---|
| Mem0 | 元数据过滤 | `app_id`(+user/agent/run) | API Key→org/project | filters 显式查 | `delete_all` 按作用域 |
| Zep | 结构 namespace | `group_id` | 应用层派生+ABAC | UserGroup 授权共享图 | 按 namespace |
| LangGraph | 结构 namespace | namespace tuple | auth handler 重写/校验 | 同 namespace 即共享 | 按 namespace |
| Letta | org/项目+共享块 | memory block | org 边界 | block attach 多 agent | 块级管理 |

## 四、对本项目的借鉴点

1. 坚持**结构隔离**，不走 Mem0 纯过滤路线。
2. `tenant_id` 只从认证状态派生，不信任请求体。
3. **只设一个 scoping 层**，避免双重作用域。
4. 会话记忆与长期快照**分开授权**。
5. 保留"有意的共享"出口（source session 克隆 + 同 namespace 授权）。
6. 删除/配额挂在 `(tenant, namespace, session)` 上。

## 来源

- Mem0 Entity-Scoped Memory: https://docs.mem0.ai/platform/features/entity-scoped-memory
- Zep Graph Namespacing: https://help.getzep.com/graphiti/core-concepts/graph-namespacing
- LangChain Isolate store data per user: https://docs.langchain.com/langsmith/store-auth
- LangChain LangGraph Stores: https://docs.langchain.com/oss/python/langgraph/stores
- AWS DynamoDB LangGraph memory: https://docs.aws.amazon.com/us_en/amazondynamodb/latest/developerguide/ddb-langgraph-memory.html
- Letta Memory blocks: https://docs.letta.com/guides/core-concepts/memory/memory-blocks
- Zep ABAC: https://www.getzep.com/blog/agent-memory-mcp/
- Cognee（P2 竞品视角）: https://www.cognee.ai/multi-tenant-ai-memory-data-isolation
