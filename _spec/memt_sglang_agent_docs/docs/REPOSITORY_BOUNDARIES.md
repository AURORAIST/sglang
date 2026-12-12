# 两仓库边界

## SGLang 仓库
SGLang 原生生命周期和资源管理的修改必须在真实 SGLang 工作树完成、测试、提交。可审查：
- SessionController；
- StreamingSession；
- Scheduler / schedule_batch；
- Batch result / KV release；
- UnifiedRadixCache；
- memory_pool；
- 对应 SGLang tests。

不得在 SGLang 加入 GDN、MemT Transaction 或 MemT StatePool。

## MemT 仓库
保留 Service、Control、WorkerSessions、StatePool、MemoryRuntime、StepPlan、PreparedGroup。只做 SGLang 适配、Memory Method 解耦、配置、测试和依赖更新。

不得复制 SGLang 源码到 MemT，不得重新实现 StreamingSession/Radix Cache。

## 推荐交付
先在 SGLang Fork 修改并提交，再让 MemT 固定依赖该 Commit。两个仓库分别提交，互相记录兼容 Commit SHA。
