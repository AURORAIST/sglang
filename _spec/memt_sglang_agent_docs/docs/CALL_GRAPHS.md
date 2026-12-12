# 调用链

以下是待在固定 Commit 复核的调用链，若实际源码不同，Agent 必须更新。

## Session Create
`SessionService._create -> WorkerControl._create -> WorkerSessions.create -> StatePool.ensure`
若 `retain_kv=True`：额外 `open_kv -> SessionController.open -> StreamingSession`。
Memory Session 总是由 WorkerSessions 创建；StreamingSession 仅为可选 native KV 资源。

## Request Prepare
`SessionService.prepare -> WorkerControl._prepare -> WorkerSessions.prepare -> SGLang Scheduler generate hook -> Req/Queue`
WorkerSessions.requests 是 PreparedRequest/Slot 的权威来源。

## Forward
`Model forward hook -> MemoryRuntime.begin -> StepPlan -> native model forward -> model Memory hook -> MemoryRuntime.run_layer -> prepare_group -> selected Method/fused compute -> MemoryRuntime.finish`
完整成功 Commit 在 `finish(True)` 中 `WorkerSessions.advance`，Receipt=APPLIED。

## Request Finish
`SGLang BatchResultProcessor -> release_kv_cache -> UnifiedRadixCache -> StreamingSession (if streaming) / normal cache path`
MemT `SessionService.finish -> WorkerControl._fence -> synchronize/fence/receipt check`。
禁止在 BatchResultProcessor 重复 advance。

## Publish
`SessionService.publish -> WorkerControl._publish -> validate transaction -> fence -> verify receipts -> if retain_kv reset_kv -> WorkerSessions.publish`
Reset 失败不允许 Publish。

## Abort
`SessionService.abort -> WorkerControl._abort -> synchronize relevant stream -> WorkerSessions.fence -> Scheduler abort if required -> WorkerSessions.abort`
必须核实 GPU 仍访问 Candidate 的可能性。

## Close
`SessionService._close -> WorkerControl._close -> stop new admission -> fence/retire active request -> native close if retained -> WorkerSessions.reset(close=True)`
不要从 SGLang `_close` 反向调用 MemT Close。

## Retract
Retract/preemption 可能可重试，不等于永久 abort。按固定 Scheduler 状态机决定 PreparedRequest 保留或清理。
