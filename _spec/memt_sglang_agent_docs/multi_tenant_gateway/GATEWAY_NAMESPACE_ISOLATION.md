# 多租户网关的 namespace 隔离方案调研

聚焦**网关层**如何做 namespace 隔离与租户路由。覆盖 LiteLLM（LLM 网关）、Kong/Envoy（通用 API 网关）、向量库 namespace（存储层对照）、PostgreSQL RLS（数据层）。
时效：2026-12 公开文档。

## 一、通用流水线

```
识别(API Key/JWT/Header) → 派生 tenant 上下文 → 改写/注入 namespace → 路由到后端 → 配额限流 → 审计计费
```

LiteLLM 把这条流水线定义为 LLM 网关标准形态：每个 user/team/project 发 virtual key，key 绑定 models/budgets/rate limits；请求携带的租户上下文决定"能访问哪些模型、从哪个预算扣、成本归谁"。

## 二、三种隔离强度模型（silo / pool / bridge）

| 模型 | 做法 | 代表 | 隔离强度 | 成本 |
|---|---|---|---|---|
| Pool（共享+逻辑隔离） | 共享集群，tenant_id 过滤或共享 namespace | PostgreSQL RLS、Mem0 过滤 | 逻辑 | 最低 |
| Bridge（共享+结构 namespace） | 共享集群，数据按 namespace 物理分区，查询被结构限制 | Pinecone namespace、LangGraph Store、Zep group_id | 结构 | 中 |
| Silo（独立实例/schema/数据面） | 每租户独立 DB/schema/数据面 | Milvus 独立 Database、Envoy Namespace Mode、Kong watchNamespaces | 物理 | 最高 |

关键证据：
- Pool：PostgreSQL RLS 用 `tenant_id = current_setting('app.current_tenant')`，tenant 从 JWT 派生；`FORCE ROW LEVEL SECURITY` 连表 owner 也无法绕过。
- Bridge：Pinecone "一个 namespace 一个租户"，serverless 下每 namespace 独立存储、搜索只扫该 namespace；Qdrant 用 user-defined sharding 把大租户放独立 shard、小租户走共享 fallback shard（**分层隔离**）。
- Silo：Milvus 提供 Database/Collection/Partition/Partition Key 四级；Envoy Gateway Namespace Mode 把数据面放进各租户 namespace。

## 三、namespace 从哪来：派生而非传入

所有可靠实现都强调：**namespace 由认证上下文派生，不信任客户端传入**。
- Azure 建议用 `X-Tenant-ID`/`X-Organization-ID`/`Host` 头标识，但校验在服务端。
- RLS 从 JWT 取 tenant 再 `SET app.current_tenant`。
- Zep/LangGraph 亦明确"namespace 过滤不能替代授权、必须从认证状态派生"。

## 四、对 MemT 网关的具体设计（若未来要做）

1. **隔离强度：MVP 选 Bridge，预留 Silo。** MemT 记忆是引擎内矩阵状态（非向量库），无法靠"加过滤"隔离，必须结构隔离。MVP 用"共享 SGLang 引擎 + 网关强制把 tenant 编进内部 session id"；大租户可独占引擎，按 tenant 路由（同 Qdrant 大租户独立 shard）。
2. **namespace 层级与编码。**
   - 逻辑：`(tenant_id, namespace, session_id)`（客户端可见）。
   - 物理：`internal_session = f"t_{hash(tenant|namespace|session)}"`（引擎可见），哈希/编码以满足 memt-core `validate_session_id` 的合法字符与长度上限。
   - Snapshot 落在同一内部命名空间前缀下，导出/导入锁定在租户内。
3. **派生点唯一 + 单一 scoping 层。** `tenant_id` 只从 `ClientConfig.api_key`（经网关认证）派生，绝不读请求体；网关已写入 tenant 后，`memt-client`/引擎不再叠加 tenant 前缀（避免 LangGraph 警告的"双重 scope"）。
4. **配额与计费挂在 namespace 上。** 照搬 LiteLLM：按 virtual key→tenant 记录并发会话数、QPS、token、Snapshot 存储。
5. **路由与粘性。** 多引擎按 internal session 一致性哈希/粘性路由，记录 `engine_id/engine_epoch`。
6. **授权与"有意的共享"。** 默认 deny 跨 namespace；同租户内多 Agent 共享记忆复用 `source session` 克隆 + 同 namespace 授权。

一句话：**Bridge 结构隔离 + 认证派生 namespace + 网关单点改写 + namespace 级配额**，与 LiteLLM、Pinecone、LangGraph 主流做法一致，避开 Mem0 纯过滤的语义陷阱。

## 来源

- LiteLLM AI Gateway: https://docs.litellm.ai/docs/simple_proxy/
- LiteLLM 多租户架构: https://docs.litellm.com.cn/docs/proxy/multi_tenant_architecture
- Kong Multi-tenancy: https://developer.konghq.com/operator/reference/multi-tenancy/
- Envoy Gateway Namespace Mode: https://gateway.envoyproxy.io/v1.5/tasks/operations/gateway-namespace-mode/
- Azure Web API Design（tenant headers）: https://learn.microsoft.com/en-au/azure/architecture/best-practices/api-design
- Pinecone Implement multitenancy: https://docs.pinecone.io/guides/index-data/implement-multitenancy
- Milvus 实现多租户: https://milvus.io/docs/zh/multi_tenancy.md
- Qdrant Multitenancy: https://qdrant.tech/documentation/manage-data/multitenancy/
- AWS PostgreSQL data access pattern（RLS）: https://aws.amazon.com/blogs/database/choose-the-right-postgresql-data-access-pattern-for-your-saas-application/
