# Source Audit Ledger

## 基线
SGLang `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`
MemT `4b08b5d54072b80221f22c912a0d560e02847295`

## 已核实的 MemT 事实
- SessionService 管 Lease、Epoch、DP Rank 和外部协议。
- WorkerSessions 管 Memory Session、Published/Candidate、PreparedRequest、Transaction、Receipt。
- `prepare` 选择 Query Published / Commit Candidate。
- `MemoryRuntime.finish(success=True)` 对完整 Commit 调用 `advance`。
- `WorkerControl._publish` 在 Retain KV 时先 reset native KV，再 publish。
- 当前 `reset_kv` 是 native close+open。
- Qwen/DeepSeek Memory 计算分布在模型适配和 Layer Block，不全在 MemoryRuntime。
- Atomic Commit Guard 不允许 Cached Prefix/不完整输入跳过必要更新。

## 已核实的 SGLang 事实
- UnifiedRadixCache 委托 Session-specific match/cache 给 StreamingSession，再处理普通 Radix Tree。
- 关闭普通 Radix Cache 不等于关闭 StreamingSession。
- `release_kv_cache` 和 BatchResultProcessor 处理原生 KV 资源释放。
- 锁定版本没有较新 main 中讨论的 RequestRetirer `release_observer` API。
- StreamingSession Abort/Close 需关注 `_inflight`、KV row、Mamba slot、ping-pong buffer。

## 当前 MemT 分支的 SGLang 交付状态
- `sglang-0.5.16` submodule gitlink 指向上游原始 Commit。
- `docx/patches/sglang-memt-integration.patch` 保存了 SGLang Scheduler、SessionController、StreamingSession 修改。
- Patch 文件不会自动修改 submodule 工作树。
- 正式安装流程是否应用此 Patch 必须检查；若未应用，部署不会获得这些源码修改。

## 必须实测
- native close+open 是否释放目标模型所有 Mamba/Conv/ping-pong/speculative state；
- deferred StreamingSession close 如何反馈 MemT；
- 每条 Scheduler abort/retract/preemption 对 PreparedRequest 的影响；
- 各模型 Memory 注入对下游 KV/Mamba 的逐层依赖；
- CUDA Graph/Overlap 下 GPU Slot 引用安全；
- Memory plugin 是否保留 fused GDN 性能。
