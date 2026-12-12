# 最终架构决策

## 1. 总原则

复用现有代码，只修改必要连接点。不要重建 Session、Request、Scheduler、Cache 或 Transaction 子系统。

## 2. 所有权

| 对象/资源 | 所有者 |
|---|---|
| MemT Service Session | MemT SessionService：Lease、Epoch、DP Rank、外部协议 |
| GPU Memory Session | MemT WorkerSessions |
| Published/Candidate Tensor | MemT StatePool |
| Native Session | SGLang SessionController |
| Native KV/Mamba Record | SGLang StreamingSession / Cache |
| Request | SGLang Req/Scheduler |
| Memory Forward | MemT MemoryRuntime / Model Hooks |

三个 Session 相关对象可以共享 Session ID，但不是同一个 Python 对象。

## 3. Session

MemT SessionService 保留外部 Session、Lease、Epoch、DP Rank。WorkerSessions 管 Memory。SGLang SessionController 仅在需要原生 Session/Streaming KV 时使用。

不得强迫每个 MemT Session 创建 StreamingSession。`req.session` 保持 SGLang 原生语义。MemT Commit 不得误入 StreamingSession continuation。MemT 客户端已提供完整 Context 时，不得让 SGLang 重复拼接历史。

## 4. Request

保留：
`SessionService.prepare -> WorkerControl._prepare -> WorkerSessions.prepare`

WorkerSessions 是 PreparedRequest 和 Slot 映射的权威来源。Req 上如增加 MemT Context，只作为关联/诊断/Metadata 输入，不能成为第二份 Slot 所有权表。

Query 读 Published；Commit 写 Candidate。

## 5. Forward

保留：
- `MemoryRuntime.begin(forward_batch)`
- `MemoryRuntime.run_layer(...)`
- `MemoryRuntime.finish(success)`

保留 StepPlan、PreparedGroup 和 fused packed kernels。Metadata 从已 Prepared 的请求构建，不在每层/每 token 查询 Session。

`MemoryRuntime.finish(success=True)` 更新 Commit Receipt；SGLang Request Finish 不重复调用 `advance()`。

## 6. Transaction

Begin：Published 复制到 Candidate。
Prepare：Commit Request 固定 Candidate。
Forward：更新 Candidate。
Finish：完整执行后 Receipt=APPLIED。
Fence：阻止新访问并确认 Request/GPU 完成。
Publish：检查 Receipt 后交换 Published/Candidate。
Abort：释放 Candidate，Published 不变。

保留 Atomic Commit Guard；不允许 Commit 通过不完整 Cached Prefix 跳过 Memory Update。当前不声称支持任意 Chunk 拆分或 Speculative Commit。

## 7. Native KV Reset 与 Close

当前 MemT `reset_kv()` 为 native `close_kv()+open_kv()`。可以先保留，但必须测试：
- native reset 不清除 WorkerSessions Memory；
- Published/Candidate 保留；
- KV/Mamba/Conv/Ping-pong 状态完整释放；
- Reset 失败时 Publish 不发生。

完整 Close 由 MemT Service/Control 外层协调。不要从 SGLang `_close()` 反向调用 MemT Close，避免递归。

## 8. Hybrid State

Full Attention KV、Mamba Temporal/Conv、Ping-pong、MemT Memory 是不同资源，不合并 Pool。Memory Version 变化可能使原生 KV/Mamba 状态失效。第一阶段采用保守策略：Retain KV Session 在 Publish 前重置所有受影响 native state；依赖图未证明前重置整个 retained session state。不要把 GDN 合入 Hybrid Kernel。

## 9. Radix Cache

第一阶段继续关闭普通 Radix Cache，但保留 StreamingSession（若 retain_kv）。未来 Memory-aware Cache Identity 需包含 Model、Memory Method/State Identity、Version/Fingerprint 和原 Cache Namespace。不同 Memory Version 不得命中不兼容 KV。Commit Prefix Hit 必须同时有匹配 Memory State Checkpoint。

## 10. 算法解耦

解耦发生在 MemT：
- Model Adapter：模型特定层位置、Projection、注入；
- Read Strategy；
- Update Strategy；
- Fusion Strategy；
- State Schema；
- MemoryRuntime：通用 Forward 调度；
- WorkerSessions/StatePool：算法无关的事务和存储。

接口允许 Fused Strategy，保留 `packed()` 等优化。替换算法不得修改 SGLang SessionController、Req、Scheduler、Cache。

## 11. 当前限制

保留同 Session 单活动 Memory Request、单活动 Transaction、Atomic Commit Guard、普通 Radix Cache 关闭、Speculative Commit 不支持。不得声称这些能力已实现。
