# MemT × SGLang 集成设计 v3：SGLang 原生生命周期宿主（MemT 只读）

状态：待确认（本轮只给设计，不写代码）
基线：SGLang `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`（0.5.16）；MemT `4b08b5d5` 的 `inference/memt_sglang`
依据：`_spec/memt_sglang_agent_docs/`（权威需求包）＋用户最新指令

## 0. 本轮约束（优先级最高）

1. 只改 SGLang 源码；**MemT 源码零修改**（不 patch、不加 plugin、不改 signature）。
2. 记忆状态由 **session 生命周期加载/释放**，而不是靠客户端额外的 control 调用。
3. MemT 的 **request 生命周期与 SGLang KV cache 生命周期一一对应**。
4. 记忆更新过程（read/update/fusion）**不进生命周期代码**，单独成模块、可独立替换。
5. 不新建平行 SessionManager / RequestManager / Scheduler / CacheManager（需求包明令禁止）。

> 与 `docx/docs/` 旧文档的差异：旧文档要求"在 MemT 里做算法解耦 + 适配 SGLang"，与第 1 条冲突。
> 本设计把解耦点放到 SGLang 侧的 policy seam（§9），MemT 仅作为只读实现与协议规范。

## 1. 前两版为什么不对

| 症状 | 后果 |
|---|---|
| 为了解耦而改 MemT（`runtime/plugin.py`、`state.py` schema、model hooks） | 违反"不改 MemT"；MemT 无法再按上游 commit 对齐 |
| 只在 `SessionController.open` 里 `bind_session`，记忆槽仍由客户端 `POST /memt/control create` 创建 | session 生命周期并没有"加载"记忆；open/close 与 memory 槽无因果关系 |
| `prepare/advance/fence` 只按 rid 触发，没有锚定 KV 的分配/释放/失效 | request 与 KV 的对应关系缺失：publish 后 retained KV 仍可被继续使用 |
| 更新过程隐含在 lifecycle 的调用链里 | 换算法要动生命周期文件 |

## 2. 两种生命周期的本质差异（本设计的地基）

| 维度 | MemT | SGLang |
|---|---|---|
| 生命周期单位 | session（记忆=矩阵状态，跨轮次常驻）；request 只是"一次读/写事务" | token/request（KV 行按 token 分配）；session 是可选扩展（StreamingSession） |
| 状态归属 | Published slot（session 级）＋ Candidate slot（transaction 级） | `req_pool_idx` / `kv` / `mamba_pool_idx`（request 级，session 可 park） |
| 释放时机 | session close（或 TTL/显式 reset） | request finish / abort / retract → `release_kv_cache` |
| 可见性变更 | `publish` 是独立控制操作，`finish ≠ publish` | 无"版本"概念；KV 一旦 park 即可复用 |

**唯一可对齐的锚点是 request 的 KV 生命周期。** 由此得到三条映射规则：

- R1：记忆槽只挂在 session 上，绝不因 request 申请/释放（request 不拥有长期记忆状态）。
- R2：request 只拿到"槽的授权视图"：query → Published slot（只读）；commit → 自己 transaction 的 Candidate slot（私有写）。
- R3：记忆版本变化（publish）会让 retained KV 失效，因此 KV 必须带 memory 版本号，版本不匹配不得继续续写。

## 3. 分层与所有权

```
┌──────────────────────────────────────────────────────────────┐
│ L2 算法层（MemT 只读）：MemoryMethod(read/update/fuse/packed)  │
│    模型块 QwenMemoryBlock / DeepSeekMemoryBlock / Nemotron     │
└───────────────▲──────────────────────────────────────────────┘
                │ policy.resolve(layer, method)   ← 唯一注入缝
┌───────────────┴──────────────────────────────────────────────┐
│ L1 SGLang 原生宿主（本次唯一修改面，不含算法）                 │
│  srt/memory/{host,config,allocation,mount,control,policy,http} │
│  + scheduler / session_controller / streaming_session / model_runner │
└───────────────▲──────────────────────────────────────────────┘
                │ 只读调用（§8 白名单）
┌───────────────┴──────────────────────────────────────────────┐
│ L0 MemT 只读：SessionService / WorkerControl / WorkerSessions  │
│    / StatePool / MemoryRuntime / snapshots / model package     │
└──────────────────────────────────────────────────────────────┘
```

| 对象 / 资源 | 所有者 | 生命周期 |
|---|---|---|
| 外部协议（lease/epoch/DP rank、事务/快照语义） | MemT `SessionService` | 进程 |
| GPU 记忆槽、Published/Candidate、receipt | MemT `WorkerSessions` + `StatePool` | session / transaction |
| 记忆槽的**创建与释放触发** | **SGLang session 生命周期**（open → create；close/reap → close） | session |
| 原生 session、turn、StreamingSession | SGLang `SessionController` | session |
| 原生 KV / Mamba / ping-pong | SGLang `StreamingSession` + cache | request → session（park） |
| 单次请求 | SGLang `Req` / `Scheduler` | request |
| 前向内的记忆执行 | MemT `MemoryRuntime`（由 L1 构造并持有） | forward step |

三者可共享同一个 session_id，但不是同一个 Python 对象。

## 4. 对象映射表

| MemT 概念 | SGLang 落点 | 说明 |
|---|---|---|
| memory session | `srt/memory/mount.py: MemorySession`（session_id → 槽）＋ `SessionSlot.memory_version` | SGLang 只存"引用 + 版本"，槽本体在 MemT `StatePool` |
| Published slot | 不落 SGLang；`WorkerSessions.pool.sessions[sid]` | 查询时由 `prepare` 给出授权视图 |
| Transaction / Candidate | 不落 SGLang；`WorkerSessions.transactions[sid]` | SGLang 只负责 fence/publish 的**时机** |
| `PreparedRequest` | `WorkerSessions.requests[rid]`（权威）＋ `Req.memory`（关联/诊断，非所有权） | rid 仍是唯一关联键 |
| Receipt | `MemoryRuntime.finish(True)` 内 `advance()` | SGLang **不得**再调用 |
| `memt|<session>|query|nonce` | `TokenizedGenerateReqInput.rid` → `Req.rid` | 与 KV 一一对应 |
| `memt|<session>|commit:<n>|nonce` | 同上，且 `session_params is None` | 不得进入 StreamingSession continuation |
| native KV retention | `StreamingSession.slots[sid]`（`req_pool_idx/kv/mamba_*`） | 新增 `memory_version` |
| `reset_kv()`（close+open） | 由 MemT `runtime/kv.py` 执行 | SGLang 提供 `SessionController` 语义，不改 MemT |
| control envelope | SGLang `srt/memory/control.py` | 传输与原协议不变 |

## 5. 生命周期对齐

### 5.1 session（记忆的加载与释放）

```
native open_session ──► SessionController.open（原生 session）
                    └─► memory.mount.open(sid)
                          ├─ 已存在（客户端先 create）→ 仅校验/绑定
                          ├─ 不存在 → worker_control({"action":"create","retain_kv":…})
                          └─ 需要 retained KV → open_kv（MemT kv.py）

native close_session / TTL reap ──► SessionController._close
                    ├─（完成原生释放，含 deferred close）
                    └─► memory.mount.closed(sid)（**单向事件**）
                          └─ worker_control({"action":"close"})  # fence → close_kv → reset(close)
```

重入规则：memory 发起的 native close 带 `closing_by_memory=True`，`closed()` 事件看到标记后只清理本地映射，不再回呼 memory close。单向、幂等、可重放。

### 5.2 query request（只读）

| 阶段 | Req / KV | MemT request |
|---|---|---|
| 准入 `_handle_generate_request` | 无 KV | `prepare(rid)` → 绑定 Published slot |
| extend 分配 | `req_pool_idx/kv` 分配 | 不变 |
| forward | KV 写入 | `begin/run_layer/finish`；只读 Published，不写槽 |
| finish ok | `cache_finished_req`；retain_kv 时 park 到 slot | `fence(sid, rid)`；receipt 语义不适用 |
| abort / retract | `release_kv_cache` | `fence`；query 可重试（只读，幂等） |

### 5.3 commit request（写 Candidate，再 publish）

| 阶段 | Req / KV | MemT request |
|---|---|---|
| `begin`（控制面） | — | Published → Candidate 复制，登记 transaction |
| 准入 | 无 KV；**禁止 cached prefix、禁止 chunk 拆分** | `prepare(rid, transaction)` → Candidate slot |
| extend/forward | KV 分配并写入；`length == request.length` | `run_layer` 写 Candidate；`finish(True)` → `advance()` → APPLIED |
| finish ok | 释放该 request 的 KV | **不 publish**（finish ≠ publish） |
| `publish`（控制面） | 先 fence 全部 session 请求；`reset_kv`（版本 +1） | 校验全部 receipt=APPLIED → 交换槽 |
| abort / retract / forward 失败 | — | `fence` → receipt=ABORTED → publish 必然失败（保守） |

### 5.4 一张图看清对齐关系

```
session:  open ────────────── (turns) ────────────── close
memory :  create+slot ── [pub v1] ─ begin/cmt/publish v2 ─ reset/release
KV     :      └─ slot(v1) ─ park ─ 失效(v2) ─ park ─ 释放
request:        req{prepare→KV→forward→finish→fence}  （可多轮）
```

## 6. 不变量（实现必须逐条测试）

1. `finish ≠ publish`：request 完成绝不改变记忆可见性。
2. commit 只写 Candidate，绝不写 Published。
3. `MemoryRuntime.finish(True)` 是 receipt=APPLIED 的唯一位置；SGLang 完成路径不得再 `advance()`。
4. publish 前必须 fence 并校验 receipt；fence 前不得释放 Candidate。
5. publish 使 retained KV 失效：slot 版本 +1；版本不匹配的续写/命中一律拒绝。
6. commit 不得有 cached prefix、不得被 chunk 拆分、不得重试（query 可重试）。
7. commit 不得成为 Streaming Request（`session_params is None`，`req.session` 保持原生语义）。
8. memory 槽在 GPU 仍在访问时不得释放（控制操作前同步 forward stream）。
9. close 幂等；deferred native close 完成后才能报告资源回收完成。
10. 关闭普通 radix cache；KV 与 MemT State 分属不同 pool，不合并。
11. 算法模块不得调用 session/transaction/publish/abort 生命周期 API。
12. 未启用 memory 的模型/请求路径行为完全不变。

## 7. SGLang 落点文件清单

| 文件 | 函数 / 位置 | 改动 | 理由 |
|---|---|---|---|
| `srt/memory/__init__.py` | 新包 | 版本/开关探测 | 单一入口 |
| `srt/memory/config.py` | 新 | 解析 `config.json.memt`、容量、identity、state 目录 | 启动即校验，失败即拒 |
| `srt/memory/allocation.py` | 新 | 复用 MemT 纯函数 `calculate_budget`/`state_bytes_per_session`，算槽预算与最低 KV | 保证 memory 槽不吃掉 KV 预算 |
| `srt/memory/host.py` | 新 | 构造 `StatePool`+`MemoryRuntime`，赋给 `model.memt_runtime`；持有 kv_sessions；暴露 `pool/begin/run_layer/finish` | 取代 monkey patch 的 `install_alloc_memory_pool_hook` |
| `srt/memory/mount.py` | 新 | session ↔ 记忆槽映射、`open/closed`、版本、幂等重入、TTL 联动 | session 生命周期加载记忆 |
| `srt/memory/control.py` | 新 | 控制面：`worker_control` 调用、流同步、TP gather；tokenizer 侧 `ControlChannel` 生命周期与 rid 前缀应答分发 | 取代 `install_scheduler_hooks`/`install_tokenizer_control` |
| `srt/memory/policy.py` | 新 | `MemoryMethodPolicy.resolve(layer, method)`；默认 identity | 更新过程解耦缝 |
| `srt/memory/http.py` | 新 | 在 `_setup_and_run_http_server` 里挂 `/memt/*`（只读调用 MemT `install_http`） | 协议零改动 |
| `srt/model_executor/model_runner.py` | `alloc_memory_pool` | 原生分配：先槽后 KV，校验 `max_total_num_tokens >= min_kv_tokens`；不重试 | 确定性、可测、无 patch |
| `srt/managers/scheduler.py` | `init_request_dispatcher` | 用 `srt/memory/control.py` 的 handler 处理 memt rid / PREFIX 控制消息（保留原 handler 为 fallback） | 唯一调度入口 |
| 同上 | `_handle_generate_request` | memt rid 准入校验：session 存在、query/commit 与 `session_params` 一致性、commit 的 prefix/length 约束；`req.memory` 只做关联 | request↔KV 对应 |
| 同上 | `open_session` / `close_session` | 调用 `memory.mount.open/close`（含 reentrancy 标记） | session 生命周期 |
| 同上 | `abort_request`、retract/preempt 路径 | 按 §5.2/5.3 区分 query/commit 的 fence 与重试 | 避免把 retract 当永久 abort |
| 同上 | `process_batch_result` 完成分支 | 只在需要时发 `fence(sid,rid)`；**不 advance** | 不变量 3 |
| `srt/session/session_controller.py` | `_close` / `maybe_reap` | 末尾发 `memory.closed(sid)` 单向事件；`open` 后发 `memory.opened(sid)` | 不反向调用、不递归 |
| `srt/session/streaming_session.py` | `SessionSlot` | 增加 `memory_version` 与 `set_memory_version`；`find_active_slot` 版本不一致即视为无槽；新槽按当前版本打戳 | 不变量 5 |
| `srt/memory/mount.py` | 会话事件 | `open` 建态；`on_native_closed` 释放；`note_publish` 升版本；`retire`/`on_retract` 绑定 request 终止 | session/request 生命周期 |
| `srt/memory/control.py` | 新 | 控制面：`dispatch_control`（前向流同步 + TP gather + 失败上抛）与 `install_tokenizer_control`（应答通道） | 取代 MemT 的 `install_*` patch |
| `srt/memory/policy.py` | 新 | `resolve(layer, compute)`；identity 默认；注册表 | 更新过程解耦缝 |
| `srt/managers/tokenizer_manager.py`（或既有 mixin） | 结果分发 | memt PREFIX 的 `GetInternalStateReqOutput` 路由给 `ControlChannel.receive` | 控制面闭环 |
| `srt/entrypoints/http_server.py` | `launch_server` | 检测到 memory 时挂 `/memt/*` 路由（在 uvicorn 启动前） | 协议入口 |
| `srt/server_args.py` | — | **不加新开关**：由 `config.json.memt` 自动启用；仅允许 `--json-model-override-args` 覆盖 `memt_runtime` | 减少参数面 |

删除（本设计替代）：`srt/memt/backend.py`、`srt/session/memt_lifecycle.py`。

## 8. MemT 只读边界（白名单）

允许调用（均为既有公开入口，不修改）：

1. `runtime.control.worker_control(scheduler, envelope)` / `PREFIX`
2. `runtime.control.ControlChannel(manager)`
3. `runtime.state.StatePool` + `runtime.executor.MemoryRuntime`
4. `runtime.worker_sessions.WorkerSessions`（仅通过 worker_control 间接使用）
5. `runtime.service.SessionService` + `runtime.http.install_http`
6. `models`（经 `SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.models` 加载）
7. 纯函数辅助：`calculate_budget`、`state_bytes_per_session`、snapshot identity

禁止：
- 调用 `runtime.hooks.install_*`（那会二次 patch SGLang）；
- 在 SGLang 里实现 GDN/记忆算法或记忆槽存储；
- 修改 MemT 任何文件（含 tests）。

启动入口随之改变：支持 `python -m sglang.launch_server`（或等价入口）＋ `config.json.memt` 自动启用；`python -m memt_sglang.launch` 保留为 legacy 路径，不再作为交付路径。

## 9. 更新过程解耦（SGLang 侧 policy seam）

```python
class MemoryMethodPolicy:
    """生命周期与算法之间唯一的接缝。默认不做任何变换。"""
    def resolve(self, layer: int, compute):  # compute 必须提供 packed / packed_query_slots
        return compute
```

- `host.run_layer()` 在转发给 `MemoryRuntime.run_layer` 之前调用 `policy.resolve(layer, compute)`。
- MemT 的模型钩子传入的是本层绑定的 compute 对象（`layer.memt`），它提供融合的 `packed(...)` 与可选 `packed_query_slots(...)`；identity 政策原样返回，首版算法与 MemT 完全一致（不拆 kernel）。
- 替换 read/update/fusion = 注册新 policy/provider；`mount.py`、`control.py`、`scheduler`、`session_controller`、`streaming_session` 一行不动。
- 强制边界测试：`srt/memory/{mount,control}.py` 不得 import torch 算法/模型/kernels；`srt/memory/policy.py` 不得 import 生命周期模块。

## 10. 验收矩阵

| # | 用例 | 断言 | 类型 |
|---|---|---|---|
| 1 | `open_session` | 记忆槽创建且与 session_id 绑定；容量满时报错且无泄漏 | unit |
| 2 | `close_session` / TTL reap | 槽释放、receipt 清理、重复 close 幂等 | unit |
| 3 | query | Published 槽内容不变；KV park 后可继续 | unit/fake |
| 4 | commit | 只写 Candidate；未 publish 时 Published 不变 | unit/fake |
| 5 | finish 后 publish | 未 fence/未 APPLIED 时 publish 失败 | unit |
| 6 | publish | retained KV 版本 +1；旧版本续写被拒 | unit |
| 7 | commit 带 cached prefix / chunk 拆分 | 准入即拒绝 | unit |
| 8 | abort / retract | query 可重试不 fence；commit fence 且 publish 失败 | unit |
| 9 | deferred close | 原生释放完成后才回收槽 | unit |
| 10 | 非 memory 模型/请求 | 行为、路由、显存不变 | unit |
| 11 | policy 替换 | 不改生命周期文件即可换 update | unit + import 边界 |
| 12 | 显存预算 | 槽预算 + `min_kv_tokens` 校验，不足即启动失败 | unit |

GPU 相关用例本轮标记 **NOT RUN**，必须显式声明，不得声称已通过。

## 11. 实施顺序（每步可独立验收）

- S1 回退：从 `MemT-1.0-main.zip` 恢复 MemT 原始文件；删除上一轮 MemT 新增文件；确认 `python -m compileall` 通过、MemT 原单测通过。
- S2 宿主：`srt/memory/{config,allocation,host,policy}` + `model_runner.alloc_memory_pool`；CPU fake runner 单测。
- S3 session：`mount.py` + `session_controller`/`streaming_session` 事件与版本；单测 1/2/9。
- S4 request 与控制面：`scheduler` 准入/终止/retract + `control.py` + `/memt/*` 路由；单测 3–8/10–12。

## 12. 回退清单

MemT（已按 `MemT-1.0-main.zip` 恢复为原始版本，并删除上一轮新增文件）：

- 删除：`runtime/plugin.py`、`runtime/method.py`、`tests/test_memory_method.py`、`tests/test_memory_plugin.py`、`tests/test_session_lifecycle.py`
- 恢复：`runtime/{state,worker_sessions,snapshots,hooks,kv,plan,prepared,executor,control,admission,service,memory_graph}.py`、`client/native.py`、`models/common/hooks.py`、`models/{qwen,deepseek,nemotron}/{integration,hf_config,model}.py`、`validation.py`、`launch.py`
- 校验：与压缩包逐字节一致；`python -m pytest tests -q` → 6 passed

SGLang（清理旧 seam）：

- 删除：`srt/memt/backend.py`、`srt/session/memt_lifecycle.py`
- 改写：`scheduler.py`、`session/session_controller.py`、`session/streaming_session.py` 中上一轮的 `memt_backend` / `attach_memt_backend` / `memory_session_id` 相关代码，收敛到 §7 的新落点
- 新增：`srt/memory/*`、`test/registered/unit/memory/*`
