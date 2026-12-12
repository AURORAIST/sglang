# MemT 仓库任务

## 1. 保留现有实现
保留：
- WorkerSessions：create/begin/prepare/advance/fence/publish/abort/reset；
- StatePool；
- MemoryRuntime begin/run_layer/finish；
- StepPlan、PreparedGroup；
- SessionService、WorkerControl、KV adapter。

不重写 SGLang 已有 Session、Scheduler、KV、Hybrid、Radix Cache。

## 2. Session/KV
- retain_kv=False 不创建 StreamingSession。
- retain_kv=True 沿用 open_kv。
- Commit 不成为 Streaming Request。
- `req.session` 保持 SGLang 语义；MemT identity 用独立 RID/Context。
- `reset_kv()` 先保留 close+open，但必须验证不清除 WorkerSessions Memory。
- Close 幂等并确认 native deferred close 完成。

## 3. Request/Forward
保留 `SessionService.prepare -> WorkerControl._prepare -> WorkerSessions.prepare`。
保留 `MemoryRuntime.begin -> run_layer -> finish`。
`MemoryRuntime.finish(success=True)` 更新 Receipt；不得在 SGLang result processor 再次 advance。
只在真实需要时添加 Req Context，不建立第二份 Slot Map。

## 4. Memory Method
将 GDN 算法从通用 Runtime/Model Hook 中分离：
- State Schema；
- Read Strategy；
- Update Strategy；
- Fusion Strategy；
- Model Adapter。

GDN 是默认实现。保留 packed/packed_query_slots fused kernel。配置必须进入正常模型加载/服务启动路径，不能只在测试手工注入。启动时校验 schema 与策略兼容。

## 5. StatePool
StatePool 管物理存储/分配/复制/清零/释放，状态结构由 Schema 声明。不得硬编码 GDN tensor 名称或模型投影布局。

## 6. 依赖
MemT 固定依赖经过测试的 SGLang Fork Commit。不能同时依赖上游 `sglang==0.5.16` 又假设未应用的 Patch 已生效。

## 7. 测试
WorkerSessions、Method Registry、GDN 数值等价、替换 Read/Update/Fusion、Retain KV Reset 保留 Memory、Close 释放资源、Reset 失败阻止 Publish、真实 SGLang 集成测试。
