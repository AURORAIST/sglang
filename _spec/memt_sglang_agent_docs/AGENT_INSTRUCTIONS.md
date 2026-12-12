# Agent Instructions — 必须先读

## 1. 任务

完成真正的 MemT × SGLang 源码集成：
- 在 SGLang 仓库实际修改原生 Session、StreamingSession、Scheduler、Request/Cache 生命周期代码及其测试。
- 在 MemT 仓库适配 SGLang 接口，保留现有 WorkerSessions、StatePool、Transaction、Receipt、Fence、Publish、Abort、MemoryRuntime。
- 将 Memory Read、Update、Fusion、State Schema、Model Adapter 解耦。
- 用真实测试证明正确性。

## 2. 两个仓库

### SGLang 仓库
基线 `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`。
重点检查：
`python/sglang/srt/session/session_controller.py`
`python/sglang/srt/session/streaming_session.py`
`python/sglang/srt/managers/scheduler.py`
`python/sglang/srt/managers/schedule_batch.py`
`python/sglang/srt/managers/scheduler_components/`
`python/sglang/srt/mem_cache/common.py`
`python/sglang/srt/mem_cache/unified_radix_cache.py`
`python/sglang/srt/mem_cache/memory_pool.py`
以及对应 SGLang tests。

### MemT 仓库
`AURORAIST/memt`，目标分支 `sglang`，基线 `4b08b5d54072b80221f22c912a0d560e02847295`。
重点检查：
`MemT-1.0-main/inference/memt_sglang/runtime/{service,control,kv,worker_sessions,state,executor,plan,prepared,hooks}.py`
`MemT-1.0-main/inference/memt_sglang/models/{common,qwen,deepseek,nemotron}/`
`MemT-1.0-main/inference/tests/`

## 3. 版本纪律

开始前记录：
`git status --short`
`git rev-parse HEAD`
`git submodule status`
`git remote -v`
`git branch --show-current`

若 HEAD 与基线不同，不得 reset 或覆盖。先审查当前提交与基线差异，再声明实际实现基线。不得把 SGLang main 的 API 直接套到锁定旧版本。

## 4. 先计划后实施

第一轮只输出逐文件修改计划。每项必须说明：
1. 仓库、文件、函数；
2. 当前实现及真实调用者；
3. 可复现问题；
4. 修改方案/伪 diff；
5. 影响的其他调用路径；
6. 测试和预期结果。

经用户确认后再大规模修改。

## 5. 必须遵守的不变量

- MemT SessionService 保留 Lease、Epoch、DP Rank 和外部协议。
- MemT WorkerSessions 保留 GPU Memory Session、Transaction、PreparedRequest、Receipt。
- MemT StatePool 与 SGLang MambaPool 独立。
- SGLang SessionController/StreamingSession 管原生 Session 和 KV/Mamba Continuation，不拥有 MemT Memory。
- 不强迫所有 MemT Session 创建 StreamingSession。
- `req.session` 保持 SGLang 原生语义；MemT 身份用独立 Context/RID。
- Request 不拥有长期 Memory State。
- Commit 写 Candidate，不直接写 Published。
- `MemoryRuntime.finish(success=True)` 是 Commit Receipt APPLIED 的权威位置；SGLang Request Finish 不得重复调用 `advance()`。
- Request Finish 不等于 Transaction Publish。
- Publish 必须 Fence 并检查 Receipt。
- GPU 仍访问的 Slot 不得释放。
- KV、Mamba、MemT State 独立管理资源。
- Memory 算法不能控制 Session/Transaction 生命周期。
- SGLang 不包含 GDN 专用计算。

## 6. 禁止事项

禁止：
- 只改 MemT，不改要求修改的 SGLang 原生源码。
- 只生成 Patch 就声称 SGLang 已修改。
- 新建平行 SessionManager、RequestManager、Scheduler 或 CacheManager。
- 把 MemT State 放进 Mamba Pool。
- 将所有 MemT Request 强制设为 Streaming Request。
- 把所有 Retract/Abort/Preemption 当成同一种终止事件。
- 在 SGLang Request Finish 重复调用 `WorkerSessions.advance()`。
- GPU 未 Fence 就释放 Candidate。
- 为抽象而拆散现有融合 GDN Kernel。
- 未运行测试就声称通过。

## 7. 两仓库交付

SGLang：
- 真实源码修改；
- SGLang 原生测试；
- 独立 Commit SHA 和测试结果。

MemT：
- 适配 SGLang Fork Commit；
- Memory Method 配置/注册；
- MemT 单元和集成测试；
- 独立 Commit SHA 和测试结果。

SGLang 修改必须进入 Fork Commit，或进入被 CI 验证的 Patch 安装流程。Patch 文件不能代替 SGLang 源码修改。

## 8. 最终报告

列出两个仓库的 Commit、所有修改文件、每个改动理由、测试命令与结果、GPU 测试状态、未完成项。没有 GPU 时明确标记 NOT RUN。
