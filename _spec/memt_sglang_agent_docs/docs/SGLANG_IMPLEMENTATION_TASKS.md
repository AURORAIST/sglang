# SGLang 原生源码任务

基线：`fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`。先核对真实 checkout。

## 1. StreamingSession
审查：
- Waiting Streaming Request Abort 是否释放 `_inflight`；
- pre-abort 是否 detach session 且不破坏已有 slot；
- mid-abort 是否释放 KV/Mamba；
- finished request 是否正确 park；
- deferred close 是否最终释放；
- lazy ping-pong buffer 是否过滤 `-1` sentinel；
- KV row / token allocator 是否 double-free 或泄漏。

如 `docx/patches/sglang-memt-integration.patch` 的修改仍必要，将其真正应用到 SGLang 工作树并逐项审查，不能盲目照搬。

## 2. Scheduler Abort/Retract
区分 waiting abort、running abort、preemption/retract、retry。Retract 可能可重试，不能全部调用永久 `session.abort_req()`。按固定版本真实状态机修改并测试。

## 3. SessionController
核查 `open/close/_close/maybe_reap/create_req/finish_req/abort_req`。不要求把 MemT Memory 生命周期塞进 SessionController。不得加入会递归触发 MemT close 的反向 Hook。

## 4. UnifiedRadixCache
验证普通 Radix Cache disabled 时 StreamingSession-specific match/cache 仍然工作。不得重新实现 Cache。

## 5. Mamba/Hybrid 释放
逐项验证 Mamba Pool index、Conv/Temporal state、ping-pong buffer、lazy extra buffer、tracking metadata、启用时的 speculative/intermediate state。只修复实证缺陷。

## 6. 测试
- waiting streaming abort releases inflight；
- pre-abort preserves existing slot；
- mid-abort no KV/Mamba leak；
- deferred close eventually frees resources；
- lazy ping-pong buffer free safe；
- radix disabled still supports StreamingSession；
- repeated close/release idempotent；
- normal non-streaming requests unchanged。

## 7. 交付
SGLang 源码实际修改、原生测试、独立 Commit SHA。GPU 测试未执行必须标记 NOT RUN。
