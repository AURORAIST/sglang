# 设计 v4（重新梳理）：session 装载记忆 / request↔KV 对齐 / 更新过程解耦

**状态：本轮只给设计，不改任何源码。**

- 唯一修改面：`sglang-0.5.16/`。`MemT-1.0-main/inference/` 与 `_pristine_memt` 一致，**MemT 零修改**（不 patch、不 hook、不加 plugin、不改签名）。
- 目标：完成 MemT 的 issue —— 在 SGLang 上搭建符合矩阵记忆（matrix memory）的架构。
- 三条硬要求：① 复用 MemT 的 session 生命周期设计，在 SGLang 上以 **session 为单位装载/卸载记忆**；② MemT 的 **request 生命周期与 SGLang KV cache 生命周期对应**；③ 不同的 mem 更新过程**解耦、可单独修改**，不集成进生命周期代码。

---

## 0. 一句话结论

把矩阵记忆做成 SGLang 原生的一条 **session 级状态面（memory plane）**：

- SGLang 的 `SessionController` / `Scheduler` / `StreamingSession` 决定**何时**（when）装载、绑定、失效、释放；
- MemT 的 `WorkerSessions` / `StatePool` / `MemoryRuntime` / `SessionService` 作为**只读依赖**决定**是什么、怎么存、怎么算**（what/how）；
- 一个 MemT request（`rid`）恰好绑定一个 SGLang `Req` 的一次 **KV 生命周期**（`req_pool_idx` 分配到最终 `release`）；
- read / update / fusion / state schema / model adapter 全部放在独立的 `srt/memory/methods/` 模块里，通过**唯一接缝** `MemoryHost.run_layer` 接入，生命周期文件不 import 算法，算法不调用生命周期 API。

---

## 1. 之前几轮为什么不对

| 做法 | 错在哪 |
|---|---|
| 为了"解耦"去改 MemT：`runtime/plugin.py`、`method.py`、`state.py` schema、model hooks | 违反"只改 SGLang"。MemT 的 session/transaction 设计恰好是**要复用的对象**，不是要修改的对象 |
| 把集成写成散落在 `scheduler.py` / `session_controller.py` / `streaming_session.py` 里的一堆 hook，靠客户端额外的 `/memt/control create` 建槽 | 没有形成"session 生命周期装载记忆"的架构：native open/close 与记忆槽之间无因果关系；换算法要动生命周期文件 |
| 只按 `rid` 触发 `prepare` / `advance` / `fence`，不锚定 KV 的申请、写入、park、释放 | MemT request 与 KV 生命周期没有对应关系；publish 后旧版本 parked KV 仍可能被续写，chunked prefill / prefix hit 会绕过必要的记忆更新 |
| 把 read/update/fusion 编进 `run_layer` 的调用链里 | 更新过程不可单独替换，生命周期和算法互相耦合 |

`docx/docs/RFC_FINAL.md` 与 `_spec/.../FINAL_ARCHITECTURE.md` 的"两仓库都改 + 在 MemT 里做算法解耦"与本轮第 ① 条冲突，本设计取代其 **分工结论**，但保留其中已核实的事实与不变量。

---

## 2. 根因：两套生命周期的阻抗不匹配（这就是问题的关键）

| 维度 | MemT（矩阵记忆） | SGLang / hybrid（token 形式 + 对应 session 设计） |
|---|---|---|
| 生命周期单位 | **session**：记忆是每层一个矩阵状态 `M(session, layer)`，跨轮次常驻；request 只是"一次读/写事务" | **token / forward step**：KV 行按 token 索引（`req_pool_idx`、`token_to_kv_pool_allocator`）；`session` 是可选扩展（`SessionController` + `StreamingSession`），只是把 KV 行 park 起来续用 |
| 状态归属 | `Published` slot（session 级）+ `Candidate` slot（transaction 级），在 `StatePool` | `req.kv`、`req.mamba_pool_idx`、conv / ping-pong 状态、`SessionSlot`，在 KV / Mamba pool |
| 释放时机 | session close（或 TTL / 显式 reset），由 `WorkerSessions.reset(close=True)` | request finish / abort / retract → `cache_finished_req` / `release_kv_cache`，或 `release_session` / `maybe_reap` |
| 可见性变更 | `publish` 是独立控制操作，`finish ≠ publish`；有版本语义 | 无"记忆版本"概念；KV 一旦 park 就可被复用 |
| 终止分类 | `fence` / `abort` / `close` 少数几类 | finish、waiting abort、running abort、retract/preemption（可能重试）、forward 失败、cache evict、deferred close 各不相同 |

由此产生 **4 个必须解决的冲突**：

1. **装载时机**：MemT 记忆由客户端 `create` 控制面触发，SGLang 的 session 由 `open_session` 触发 → 必须由 SGLang 的 session 事件驱动装载。
2. **语义完整性**：MemT commit 要求"一次完整 prefill 完整更新 Candidate"，而 SGLang 会 chunked prefill、radix/prefix hit、retract 重试 → 必须用 **KV 生命周期**（一次 pool 分配到最终释放）来界定"一次 request"，并在准入时拒绝会跳过更新的路径。
3. **可见性/失效**：`publish` 让记忆版本变化，而 parked KV（`SessionSlot`）与缓存前缀是按旧记忆算出来的 → KV 必须携带 `memory_version`，版本不匹配不得续写/命中。
4. **终止映射**：不能把 SGLang 的所有终止事件一律映射成 MemT `abort`；query 只读可重试，commit 写 Candidate 必须保守 fence。

**唯一能同时对齐两者的锚点就是 request 的 KV 生命周期。** 这正是"session 装载 + request↔KV 对应"两条要求的来源。

---

## 3. 总纲

### 3.1 三条映射规则

- **R1（session 装载）**：记忆槽只挂在 session 上，由 `open_session` 装载、由 native close 完成 / TTL reap 卸载；request 绝不申请或释放长期记忆状态。
- **R2（request↔KV）**：一个 `rid` ↔ 一个 `Req` ↔ 一次 `req_pool_idx` 生命周期 ↔ 一个 `PreparedRequest`。KV 的**出生**（准入 + 分配）、**前进**（forward step）、**死亡**（finish / abort / retract 释放）分别驱动 MemT 的 `prepare`、`begin/run_layer/finish`、`fence`。rid 不跨 KV 生命周期复用，KV 不跨 rid 复用。
- **R3（版本一致性）**：KV 行 / `SessionSlot` / 缓存前缀都打 `(session_id, memory_version, method_identity)` 戳；`publish` 升版本后，旧戳一律失效。

### 3.2 所有权（谁拥有什么，谁只拥有"何时"）

| 对象 / 资源 | 所有者 | 生命周期 |
|---|---|---|
| 外部协议（lease / epoch / DP rank、事务与快照语义） | MemT `SessionService`（只读依赖） | 进程 |
| GPU 记忆槽、Published / Candidate、receipt、transaction | MemT `WorkerSessions` + `StatePool` | session / transaction |
| **装载与释放的时机** | **SGLang `SessionController` 的 open / close / reap 事件** | session |
| native session / turn、`StreamingSession` | SGLang `SessionController` | session |
| native KV / Mamba / conv / ping-pong | SGLang `StreamingSession` + cache + pool | request → session（park） |
| 单次请求及其 KV | SGLang `Req` / `Scheduler` | request |
| 前向内的记忆执行 | MemT `MemoryRuntime`（由 SGLang `MemoryHost` 持有） | forward step |
| **更新过程（read/update/fusion/schema/adapter）** | **`srt/memory/methods/` 可替换模块** | 配置期 |

三者（MemT service session、SGLang native session、GPU memory session）共享 `session_id`，**不是同一个 Python 对象**，也不合并成新的 SessionManager。

### 3.3 分层与目录（唯一新增命名空间 `srt/memory/`）

```
L3 控制面（MemT 协议零改动，SGLang 只提供传输）
   srt/memory/control.py        worker_control / ControlChannel / /memt/*
   srt/memory/http.py           （可选，路由挂载点）
                    │ 只发"何时"，不碰算法
L1 生命周期宿主（SGLang 原生，禁止 import 算法）
   srt/memory/lifecycle/session.py   SessionMemory：装载/卸载/版本/幂等/单向事件
   srt/memory/lifecycle/request.py   RequestBinding：rid ↔ Req ↔ KV 生命周期
   srt/memory/lifecycle/events.py    事件类型 + port（窄接口，不依赖 torch 算法）
   srt/memory/host.py                MemoryHost：begin / run_layer / finish 代理
   srt/memory/config.py              自动探测（HF config 的 memt / memt_runtime）
   srt/memory/allocation.py          StatePool 先于 KV pool 分配 + 预算校验
                    │ 唯一接缝：method.resolve(layer, compute)
L2 更新过程（可单独修改，禁止 import 生命周期模块）
   srt/memory/methods/registry.py    注册 / 启动期校验 / 选择
   srt/memory/methods/identity.py    默认：原样使用 MemT 绑定的 compute（packed）
   srt/memory/methods/<name>/        read.py / update.py / fusion.py / schema.py / adapter.py
                    │ 只读调用（白名单 §6.4）
L0 MemT 只读依赖
   SessionService / WorkerControl / WorkerSessions / StatePool / MemoryRuntime
   StepPlan / PreparedGroup / snapshots / models（只读导入模型类，见 §6.5）
```

**不新建**平行 SessionManager / RequestManager / Scheduler / CacheManager；只在既有 SGLang 生命周期函数上加**事件出口**。

---

## 4. session 生命周期：装载与卸载

**open 是"一个事件、两层状态"**，且只能有一个 session 创建者：

```
SGLang /open_session（唯一事件源，tokenizer 侧）
   └─► SessionService.control({"action":"create", ...})   [MemT 只读]
          └─ lease / epoch / DP rank / capacity 由 MemT 原设计决定（service.py:222-275）
                 └─ ControlChannel → 该 DP rank 的 GetInternalStateReq
                        └─ worker_control(create) → WorkerControl._create
                               ├─ WorkerSessions.create → StatePool.ensure（记忆槽装载）
                               └─ retain_kv: open_kv → SessionController.open(streaming=True)
                                      └─ on_session_opened(sid) → SessionMemory.adopt(sid)
                                             （只绑定 + 版本戳，不再 create / open）
```

**仲裁规则**（避免双 open）：`/open_session` 在 memory 模型下以 `SessionService.control(create)` 为唯一创建路径；发给 scheduler 的 `OpenSessionReqInput` 走 **幂等 adopt 分支**（`Scheduler.open_session` 不再调 `SessionController.open`）。`retain_kv=False` 时 `open_kv` 不发生，由该 adopt 分支在需要时调一次 `SessionController.open` 并同样发 `on_session_opened`。`SessionController.open` 是 `on_session_opened` 事件的唯一发出点。

| 分支 | 规则 |
|---|---|
| `retain_kv=True`（`--enable-streaming-session`） | native streaming session 由 **`open_kv`** 在 `worker_control(create)` 内部创建；`Scheduler.open_session` **不得**再调 `SessionController.open`，否则 `open_kv` 报 "Native KV session already exists"。SGLang 提供一个**幂等的 adopt 分支**即可 |
| `retain_kv=False` | 由 `SessionController.open` 自行建 native session（无 `StreamingSession` 资源），与 `StatePool.ensure` 互不冲突 |
| DP rank 亲和 | `SessionService._create` 选 rank，`service.prepare` 把请求路由到 `state.rank`；`SessionController` 是每 scheduler 一份，因此 memory session / native streaming session 只需存在于该 rank。`SessionMemory` 记录 `sid → rank`，其它 rank 的 adopt 只做版本对齐，不分配槽 |
| 已存在记忆会话（客户端先 `create`） | `_adopt(sid)`，只校验与绑定，不重复分配；兼容旧协议，不作为主路径 |

这一条是"复用 MemT 设计"的核心：**不绕开 `SessionService` 直接 `worker_control(create)`，也不让 scheduler 抢先建 native session**；SGLang 只决定"何时触发这个事件"。

**close / publish 事件表**

| SGLang 事件（落点） | 记忆侧动作 | 说明 |
|---|---|---|
| `Scheduler.close_session` / TTL `SessionController.maybe_reap` | `SessionController._close`：若 `session.streaming and session._inflight` → `close_on_finish` 延迟；否则 `tree_cache.release_session` → 删 `sessions[sid]` → `on_session_closed(sid)` | native KV（含 deferred close）真正释放完才发事件 |
| `on_session_closed`（单向） | 先把 `sid` 从 `runtime.kv_sessions` 摘除 → `SessionMemory.close` → `worker_control({"action":"close"})` → MemT `WorkerControl._close` → `sessions.reset(close=True)` / `StatePool.release`；清 `memory_versions[sid]` | 摘除 `kv_sessions` 使 MemT 的 `_close` 跳过 `close_kv`，**从而不反向回调 native close**；配合 `_closing` 幂等集合，无递归；TTL 与显式 close 同一路径 |
| `publish`（控制面，step 之间） | `note_publish(sid)` → `version += 1` → `StreamingSession.set_memory_version(sid, v)` | 旧 `SessionSlot` 保留自己的戳，靠不一致而失效，不重写历史 |

**顺序与原子性**（关键，来自 MemT 只读事实）：`retain_kv=True` 时 native session 与记忆槽由**同一个** `create` 建立，不能拆成两次 open；`retain_kv=False` 时两者分别建立。create 失败 → MemT `_create` 自己 `reset(close=True)` 回滚，SGLang 不返回 success、不留半开 session。close 顺序相反：native KV 全部释放 → 才释放记忆槽。`_run_control` 在 forward stream 上 `synchronize()` 后再执行，保证 GPU 不再访问被释放的槽。

**版本**：`StreamingSession.memory_versions: Dict[str,int]`（`None` = 非 memory session，原生行为完全不变）；`SessionSlot._new_slot` 用当前版本打戳；`find_active_slot` 在 `slot.memory_version != current` 时返回 `None`。

---

## 5. request ↔ KV 生命周期对齐（核心）

### 5.1 绑定关系

```
公开 rid : memt|<session>|query|nonce    或  memt|<session>|commit:<n>|nonce
   │  MemoryRequestMiddleware 在 /generate 上调 service.prepare
   ▼
内部 rid : memt|<session>|query|uuid4hex  或  memt|<session>|commit:<n>|uuid4hex
   │  （service.prepare 生成，写入 forwarded["rid"]，即 Req.rid）
   ├── WorkerSessions.requests[rid] = PreparedRequest  ← 权威 slot 视图（Published / Candidate）
   ├── Req.rid = 内部 rid                              ← SGLang 请求身份
   ├── Req.req_pool_idx / Req.kv / mamba_*            ← 一次 KV 生命周期
   │      retain_kv query 另带 session_params={"id": session}（原生 append-only 续写）
   └── RequestBinding.bind(rid, req, version)         ← SGLang 侧仅存"关联 + 版本"，不存槽所有权
```

`Req` 上若加 `memory` 字段，仅为关联/诊断；**绝不**成为第二份 slot 所有权表；`req.session` 保持 SGLang 原生语义，MemT 身份只走 `rid`。

MemT 侧的 request 尾部本来就是 **KV-aware** 的：`SessionService.finish` 先 `fence`，校验 commit 的 `receipts[nonce]==APPLIED`，再轮询 `kv_status()["inflight"]` 直到原生 KV 退休，最后用 `context_ids = pending_input + output` 确认可续写前缀（`service.py:481-529`、`runtime/kv.py:35-48`）。SGLang 侧要做的不是发明新的对应关系，而是让 `fence` / `session_params` / `release_kv_cache` / `SessionSlot` park 与这条既有链路**对齐**，并在 publish 时补上版本失效。

### 5.2 事件对照表

| # | SGLang KV 生命周期事件 | 落点 | MemT request 动作 | 约束 |
|---|---|---|---|---|
| 1 | 准入（KV 尚未分配） | `Scheduler._handle_generate_request` | `check_admission`：`PreparedRequest` 存在且未 complete；`session_params.id == sid`；commit 必须 `session_params is None`、`len(input_ids) == request.length`、无 chunked prefill、无 cached prefix | 拒绝直接 `AbortReq`，**不分配任何 KV**；commit 不得进 `StreamingSession` continuation |
| 2 | KV 出生（`match_prefix` / `alloc_req_slots` 得 `req_pool_idx`） | `schedule_batch` / `mem_cache/allocation.py` | `RequestBinding.bind`：记录 `(rid, req_pool_idx, memory_version)`；query 若命中 prefix，校验前缀戳与当前版本/方法一致 | 无匹配戳的 prefix 一律不得命中 |
| 3 | 每个 forward step | `ModelRunner.forward` → `MemoryHost.begin(forward_batch)` → `MemoryRuntime.begin` 构建 `StepPlan`；`MemoryHost.run_layer` → `method` → `MemoryRuntime.run_layer` | query 读 Published；commit 写 Candidate；`MemoryRuntime.finish(success=True)` 内 `advance()` → receipt=APPLIED | **唯一** receipt 权威位置；SGLang 完成路径不得再 `advance()` |
| 4 | finish ok | `process_batch_result` → `cache_finished_req` | `retain_kv` 时 park 到 `SessionSlot`（打当前版本戳）；否则 `release_kv_cache`；随后 `RequestBinding.retire` → `fence(sid, rid)` | **finish ≠ publish**；不 publish、不 advance |
| 5 | abort（waiting / running） | `Scheduler.abort_request`、`release_aborted_request` | `fence(sid, rid)`；query 只读；commit 写过的 Candidate 不得当作已提交 | 不把 abort 当 publish |
| 6 | retract / preemption | `ScheduleBatch.retract_decode` 及调度回环 | **query**：保留 `PreparedRequest`，KV 释放后允许在新一次 KV 生命周期里重新 bind（只读、幂等）；**commit**：直接 `retire`/fence，publish 必然失败（保守） | retract ≠ abort；commit 原子性要求恰好一次完整 forward |
| 7 | forward 失败 / 异常 | `MemoryHost.finish(success=False)` | Candidate 保留但 receipt 不 APPLIED，publish 前 fence 校验必然失败 | 不留"半提交"可见状态 |
| 8 | cache evict / `release_session` | `UnifiedRadixCache` / `StreamingSession.release_session` | 只释放 native 资源；**不动** `StatePool`；检查是否有 GPU in-flight 引用 | KV / Mamba / MemT State 三个 owner 独立 |
| 9 | `publish`（控制面，非 KV 事件） | `dispatch_control` → `worker_control` | fence 该 session 全部 request → 校验全部 receipt=APPLIED →（retain_kv 时 native reset）→ 交换 Published/Candidate → `note_publish` 升版本 | 在 step 之间、forward stream 同步后；reset 失败则 publish 失败且可恢复 |

### 5.3 版本化 KV 与 cache identity

- 首版 `--disable-radix-cache`；这不等于关闭 `StreamingSession`（`UnifiedRadixCache` 先委托 session-specific 匹配）。
- 未来启用缓存时，cache key 必须包含 `model + method_identity + state_schema/fingerprint + memory_version + session_id + 原 namespace`，而不只是 session id。
- **Commit prefix hit 必须同时有匹配的 Memory state checkpoint**：KV-only 前缀复用不足够，因为被跳过的前缀本应推进记忆状态。

### 5.4 时序

```
session :  open ─────────────── (turns) ───────────────────────── close / reap
memory  :  create+slot(v0) ─ begin/cmt/publish(v1) ────────── release
KV      :      └─ slot(v0) ─ park ─ 失效(v1) ─ park ─────────── release
request :        req{ 准入 → req_pool_idx → steps → finish → fence }
                      └──────── 一个 KV 生命周期 = 一个 memt request ────────┘
```

---

### 5.5 KV 事件锚点：把钩子放在"KV 生命周期"上，而不是"调度流程"上

这是与现状实现最本质的区别。SGLang 已有一个**单一漏斗**：`mem_cache/common.py:release_kv_cache(req, tree_cache, is_insert)`，被 `batch_result_processor` 的 finish 路径、`schedule_batch.release_req`（retract）、`abort` 路径共同调用。因此 request↔KV 对齐只需要一组**窄事件出口**，不需要在 scheduler 里到处插 hook：

| KV 事件 | 唯一落点（真实函数） | 发出的事件 |
|---|---|---|
| KV 出生 | `mem_cache/allocation.py:alloc_for_extend`（`req.kv = ReqKvInfo(...)`）/ `ReqToTokenPool.alloc` | `on_kv_bound(rid, req_pool_idx, memory_version)` → `RequestBinding.bind` |
| 前缀命中 / 续写 | `Req.init_next_round_input` → `tree_cache.match_prefix` → `StreamingSession.try_match_prefix` / `find_active_slot` | `on_kv_restored(rid, slot, version)`；版本不一致即拒绝（已有实现） |
| KV park（未真正死亡） | `StreamingSession.try_cache_finished_req` → `SessionSlot.save_from_req` | `on_kv_parked(rid, slot)`；请求可 fence，但 slot 仍属于 session |
| KV 死亡 | `mem_cache/common.py:release_kv_cache`（`req.kv = None`、`req_to_token_pool.free`） | `on_kv_released(rid, reason)`；`reason ∈ {finish, abort, retract, forward_fail}`，据此决定 fence / 保留 / 重试 |
| session 级 KV 释放 | `StreamingSession.release_session` / `_free_slot_mamba` | `on_session_kv_released(sid)`；只释放 native 资源，**不碰** `StatePool` |
| cache evict | `mem_cache/common.py:evict_from_tree_cache` / `UnifiedRadixCache.evict` | 不产生 Memory 事件（KV 与 State 独立） |

`reason` 由**调用方在调用 `release_kv_cache` 时给出**（SGLang 源码内可加一个枚举参数或 `req` 上的既有 `finished_reason` / `to_finish` / `is_retracted` 判定），从而把 "finish / abort / retract / forward 失败" 区分开，而不是像现状那样在 `process_batch_result` 尾部一律 `on_step_finished`。

---

## 6. 更新过程解耦（不同的 mem 更新过程不集成、可单独修改）

### 6.1 唯一接缝

MemT 的 model hooks 通过 `model.memt_runtime` 调用 `begin / run_layer / finish`，其中 `QwenMemoryHooks._prepare` 的实际调用是 `runtime.run_layer(index, hidden, output, layer.memt)`（`models/qwen/integration.py:68-76`）。因此**不需要改 MemT**就能插入解耦点：

```
MemT model hook ─► MemoryHost.run_layer(layer, hidden, output, compute)
                        │ compute = layer.memt（MemT 绑定块，提供 packed / packed_query_slots）
                        └► method.resolve(layer, compute) -> compute'
                                   └► MemoryRuntime.run_layer(layer, hidden, output, compute')
                                          └► compute'.packed(...) / .packed_query_slots(...)
```

`MemoryRuntime._run_prepared` 只要求 `compute` 满足**鸭子类型**：`packed(hidden, states, *, lengths, commit, write_states)`，可选 `packed_query_slots(hidden, state_pool, slots, *, lengths)`（`runtime/executor.py:75-144`）。所以替换 read/update/fusion 的正确姿势是**换掉这个 compute 对象**（或包装它），而不是改 `MemoryRuntime`、改 MemT、或在生命周期代码里塞算法。`StepPlan` 由 `MemoryRuntime.begin` 从 `ForwardBatch` 一次性构建，method 不做每 token / 每层 session 查询。

生命周期文件（`lifecycle/*`、`control.py`、`scheduler.py`、`session/*`）只认识 `MemoryMethod` 这个**窄 Protocol**，永远不 import 具体算法；具体 method 由 `registry` 在启动期解析。

### 6.2 接口（契约，不是已有 API）

```python
class MemoryMethod(Protocol):
    name: str
    identity: str                                  # 参与 cache identity / 版本戳
    def validate(self, ctx: MemoryContext) -> None: ...  # 启动期校验 shape/dtype/layer/device/CUDA Graph
    def on_step(self, plan: Any) -> None: ...            # 可选：step 级元数据，不做每 token Python 分发
    def resolve(self, layer: int, compute: Any) -> Any: ...  # 返回满足 packed 鸭子类型的对象
```

`MemoryHost.run_layer` 里只有一句 `self._runtime.run_layer(layer, hidden, output, self.method.resolve(layer, compute))`；`MemoryHost.begin/finish` 原样转发 `MemoryRuntime.begin/finish`（`finish(True)` 仍是 receipt=APPLIED 的唯一位置）。

一个 method 模块内部**自行组合**（彼此独立、可单独改）：

```python
srt/memory/methods/<name>/
    schema.py    # allocation spec / copy / clear / export / import
    read.py      # MemoryReadStrategy: prepare / execute
    update.py    # MemoryUpdateStrategy: prepare / execute
    fusion.py    # MemoryFusionStrategy: fuse
    adapter.py   # 层位置 / projection / shape / 注入点 / 依赖声明
    method.py    # 组合上述端口；或 FusedMethod 直接实现 execute_fused
```

- 默认 `identity.py` 原样返回 MemT 自带的 `compute`，**保留 `packed()` / `packed_query_slots()` 融合 kernel 与逐位一致的数值**，首版算法与 MemT 完全相同。
- 允许 fused 实现直接提供自己的 `packed` / `packed_query_slots`（`FusedMemoryStrategy`），**不强制**为接口整洁拆成多次 kernel launch。
- 替换 read、update 或 fusion = 改对应模块 / 注册新 method；`lifecycle/*`、`scheduler.py`、`session_controller.py`、`streaming_session.py` 一行不动。
- 兼容性（state schema ↔ read/update/fusion 的张量契约、layer binding、query slot、checkpoint、chunk update、CUDA Graph）在**启动期**校验，不在活请求里报错。

### 6.3 注册与配置

- `methods/registry.py`：`register_method(name, factory)` + `resolve_method(name)`；`SGLANG_MEMORY_METHOD`（或 `--json-model-override-args`）选择，默认 `identity`。
- 配置示例（示意，不新增必填 server arg）：
  `{"memory": {"method": "gdn2", "read": ..., "update": ..., "fusion": ..., "state_schema": ..., "model_adapter": ...}}`
- 启动期校验：HF config 的 `memt` / `memt_runtime` 段 + `model.memt_state_shapes` + `RuntimeConfig` + `StatePool` 预算（`calculate_budget` / `state_bytes_per_session` / `validate_native_kv_capacity`）；`min_kv_tokens` 不满足即启动失败，避免记忆槽吃掉 KV 预算。

### 6.4 边界与强制测试

| 规则 | 检查方式 |
|---|---|
| 生命周期层不得 import `methods/*` 具体实现、torch 算法、模型 kernel | import-boundary 单测（AST/导入图） |
| method 不得调用 `worker_control` / `prepare` / `fence` / `publish` / `abort` / `advance` / `StatePool.take_slot` | 同上，反向 import-boundary 单测 |
| MemT 只读白名单：`runtime.control.worker_control`、`ControlChannel`、`StatePool`、`MemoryRuntime`、`SessionService`、`runtime.http.install_http`、`models`（只读导入模型类，见 §6.5）、纯函数辅助 | 审查 + 禁止调用 `runtime.hooks.install_*`（会二次 patch SGLang） |
| 换一个 update 过程后生命周期 diff 为空 | `git diff -- srt/memory/lifecycle srt/managers/scheduler.py srt/session` 断言为空 |
| 未启用 memory 的模型 / 请求路径行为、路由、显存完全不变 | 回归单测 |

### 6.5 禁止 MemT 二次 monkey patch（交付路径决策）

`sglang.srt.models.registry` 加载外部模型包时，`memt_sglang/models/qwen3_5_moe.py:5` 在**导入期**执行 `install_sglang_hooks()`，进而包装 `ModelRunner.alloc_memory_pool`、替换 `Scheduler.get_internal_state` / `handle_generate_request` 等。若仍用 `SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.models`，就会出现"SGLang 原生实现 + MemT 运行时补丁"两套入口并存（两边都会因 `already owns a runtime` 报错），与"解耦、只改 SGLang 原生源码"冲突。

**决策**：
- 交付路径**不依赖** `SGLANG_EXTERNAL_MODEL_PACKAGE` 与 `python -m memt_sglang.launch`；由 SGLang 原生 `models/registry.py`（或 `--json-model-override-args`）注册 memory 架构，直接从 `memt_sglang.models.<family>.model` 导入模型类，**不经过会执行 `install_sglang_hooks()` 的 registry-entry 模块**。
- SGLang 侧提供**启动期断言**：`Scheduler.get_internal_state` / `handle_generate_request` / `ModelRunner.alloc_memory_pool` 未被替换、不存在 `_memt_control_installed`，否则启动失败。
- legacy 启动器与 `runtime/hooks.install_*` 只作为兼容路径保留，不得作为交付路径；`runtime/http.py:install_http`、`runtime/control.py:worker_control`、`ControlChannel`、`StatePool`、`MemoryRuntime` 等**只读入口**照常复用（这正是"复用 MemT 设计"的边界）。

---

## 7. 文件级改动清单（**只改 SGLang**）

| 文件 | 位置 / 函数 | 改动 | 理由 |
|---|---|---|---|
| `srt/memory/**` | 新包 | 按 §3.3 分层：`lifecycle/{session,request,events}.py`、`methods/*`、`host.py`、`control.py`、`config.py`、`allocation.py` | 单一入口、边界清晰 |
| `srt/session/session_controller.py` | `open` / `_close` / `maybe_reap` | 加 `on_session_opened` / `on_session_closed` 两个**单向事件出口**；保留 deferred close 语义 | session 装载/卸载时机；不反向调用 |
| `srt/session/streaming_session.py` | `SessionSlot` / `set_memory_version` / `_new_slot` / `find_active_slot` | 增 `memory_version` 戳；版本不一致即视为无槽；`release_session` 只释放 native | R3 版本一致性 |
| `srt/managers/scheduler.py` | `init_request_dispatcher` / `get_internal_state` | 控制消息（PREFIX）分发给 `control.dispatch_control`；保留原 handler 为 fallback | 控制面，零协议改动 |
| 同上 | `_handle_generate_request` | `check_admission`（§5.2 #1），`Req.memory` 仅作关联 | request↔KV 对应的入口 |
| 同上 | `process_batch_result` / `abort_request` / retract 路径 | 只传递终止 `reason`；**不 advance**、不在此处 fence | 终止分类下移到 KV 事件 |
| 同上 | `open_session` / `close_session` / `create_session_memory` | 幂等 adopt / 单向 close，绑定 `on_session_closed`；不抢先建 native session | session 生命周期 |
| `srt/mem_cache/common.py` | `release_kv_cache` / `evict_from_tree_cache` | 发 `on_kv_released(rid, reason)`；evict 不产生 Memory 事件 | **唯一 KV 死亡漏斗** |
| `srt/mem_cache/allocation.py` | `alloc_for_extend` / `alloc_req_slots` | 发 `on_kv_bound(rid, req_pool_idx, version)` | KV 出生锚点 |
| `srt/managers/schedule_batch.py` | `Req`（`prefix_indices` / `req_pool_idx` / `finished_reason`） | 若需 `Req.memory` 仅作关联；`init_next_round_input` 的 prefix 校验带版本/方法戳 | 不成为第二份 slot 所有权表 |
| `srt/managers/tokenizer_manager.py`（或既有 mixin） | 结果分发 | 原生路由 `GetInternalStateReqOutput` 给 `ControlChannel.receive`，**不用 monkeypatch** `_result_dispatcher` | 控制面闭环、解耦 |
| `srt/entrypoints/http_server.py` | `launch_server` / `_setup_and_run_http_server` | uvicorn 启动前挂 `/memt/*`（`install_http`） | 外部协议零改动 |
| `srt/model_executor/model_runner.py`（+ `kv_cache_configurator.py`） | `init_memory_pool` / `alloc_memory_pool` | `allocate_memory_state` 先建 `StatePool` 与 `MemoryHost`（`model.memt_runtime`），再算 KV；`finalize_memory_state` 校验 `max_total_num_tokens >= min_kv_tokens` | 确定性显存预算、无运行时 patch |
| `srt/mem_cache/unified_radix_cache.py` | session 委托处 | 仅把版本/identity 传给 `StreamingSession`；不重写 cache | 首版禁用普通 radix |
| `test/registered/unit/memory/**` | 新增 | §9 验收用例（fake runner / fake pool，CPU 可跑） | 可复现证据 |

`server_args.py` **不加必填开关**：由 HF config 自动探测；method 选择用 env / json override。

---

## 8. 不变量（逐条测试）

1. 记忆状态只属于 session，`Req` 不拥有长期记忆状态。
2. 一个 `rid` ↔ 一次 KV 生命周期；rid 与 `req_pool_idx` 不跨生命周期复用。
3. commit = 一次未拆分、无 cached prefix、无 speculative 的完整 prefill；query 可重试。
4. `finish ≠ publish`；`MemoryRuntime.finish(success=True)` 是 receipt=APPLIED 的唯一位置。
5. commit 只写 Candidate，绝不写 Published；fence 前不释放 Candidate，publish 前必须 fence 并校验 receipt。
6. KV / `SessionSlot` / 缓存前缀带 `(sid, version, method_identity)`；publish 升版本后旧戳不得续写/命中。
7. native KV、Mamba/conv/ping-pong、MemT StatePool 三个 owner 独立，不合并 pool、不互相释放。
8. finish / abort / retract / forward 失败 / cache evict / deferred close 分别处理，retract ≠ abort。
9. GPU in-flight 槽不得释放（控制操作在 forward stream 同步后执行）。
10. close 幂等；native deferred close 完成后才回收记忆槽。
11. method 不得改变 Session / Transaction / Request 生命周期；生命周期文件不含算法。
12. 未启用 memory 的路径逐字节等价（行为、路由、显存）。

---

## 9. 验收矩阵与实施顺序

| # | 用例 | 断言 | 类型 |
|---|---|---|---|
| 1 | `open_session` | 记忆槽装载且与 sid 绑定；容量满时报错且无泄漏；native 未 open 成功不装载 | unit |
| 2 | `close_session` / TTL reap | native 释放完成后才释放记忆槽；重复 close 幂等、无反向递归 | unit |
| 3 | query | Published 内容不变；KV park 后可续写；版本戳一致 | unit/fake |
| 4 | commit | 只写 Candidate；未 publish 时 Published 不变；APPLIED 只出现一次 | unit |
| 5 | finish 后 publish | 未 fence / 未 APPLIED 时 publish 失败 | unit |
| 6 | publish | 版本 +1；旧版本 `SessionSlot` 续写/命中被拒 | unit |
| 7 | commit 带 cached prefix / chunk 拆分 / retract | 准入即拒；retract 后 publish 失败 | unit |
| 8 | abort / forward 失败 | 分类正确，无"半提交"可见 | unit |
| 9 | deferred close | 原生释放完成后才回收槽 | unit |
| 10 | 非 memory 模型/请求 | 行为、路由、显存不变 | unit |
| 11 | **method 替换** | 换 read/update/fusion 后生命周期 diff 为空；identity 数值与 MemT baseline 一致 | unit + import 边界 |
| 12 | 显存预算 | 槽预算 + `min_kv_tokens` 校验，不足即启动失败 | unit |

GPU 相关用例必须显式标记 **NOT RUN**，不得声称已通过。

实施顺序（每步独立验收，不一次性改多个生命周期权威）：
**S1 宿主**（`config/allocation/host/methods/identity` + `model_runner`）→ **S2 session**（`lifecycle/session.py` + `session_controller` 事件 + `streaming_session` 版本）→ **S3 request**（`lifecycle/request.py` + scheduler 准入 + §5.5 的 KV 出生/死亡事件锚点）→ **S4 控制面**（`control.py` + tokenizer 原生路由 + `/memt/*`）→ **S5 验收/数值比对**。

---

## 10. 现状实现与本设计的差距（为什么"感觉做得不对"）

对当前 `srt/memory/*` + scheduler/session 改动做的只读核查结论（MemT 侧已确认零修改，与 `_pristine_memt` 逐字节一致）：

| # | 现状 | 差距 |
|---|---|---|
| 1 | `Scheduler.open_session` 直接 `memory.open` → `worker_control(create)`，**绕开** `SessionService`；`SessionController.open` 只在 `retain_kv` 时由 MemT `open_kv` 间接调用 | 没有 lease/epoch/DP rank；`/memt/control` 仍被需要，之后 `create` 还会与已 adopt 的槽冲突；`--enable-streaming-session` 关闭时 native session 根本不存在。即"session 生命周期装载记忆"只做了一半 |
| 2 | 准入在 `handle_generate_request` 的 recv 层，结束在 `process_batch_result` 尾部按 `finished_reason`/`to_finish` 触发 | **钩子在调度流程上，不在 KV 生命周期上**：`req_pool_idx` 分配、`prefix_indices` 命中、`release_kv_cache`、`SessionSlot` park 处零 memory hook；commit 的 cached-prefix / prefix 检查缺失。request↔KV 对应并未建立（只有 `SessionSlot.memory_version` 版本戳做对了） |
| 3 | `policy.py` 只有 `resolve(layer, compute)` + 一个 `identity`，env 选择，校验仅 "name 是 str / resolve 可调用" | 只是**整对象替换**，read / update / fusion 仍熔在 MemT 的 `packed` 里；没有独立策略接口、没有兼容性校验、没有生产注册的替代实现。"解耦可单独修改"不成立 |
| 4 | `install_tokenizer_control` 运行时替换 `manager._result_dispatcher`；`SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.models` 仍会触发 MemT `runtime/hooks.install_alloc_memory_pool_hook` 包装 `ModelRunner.alloc_memory_pool` | 与"只改 SGLang 原生代码、不 monkey patch"相冲突；新旧两套分配/控制入口并存，存在"already owns a runtime"互相报错的风险 |
| 5 | 重入靠 `_NATIVE_RESET_ACTIONS` 动作名白名单；无 `closing_by_memory` 标记 | 用"猜动作名"代替显式单向事件，任何白名单外的 native close 都被当成 session 结束 |
| 6 | 测试只有 `test/registered/unit/memory/` 下的 fake mount/host/policy/server-defaults 单测，未注册进 suite | 验收矩阵中 KV 对应、query/commit 槽语义、finish≠publish、publish 使 `find_active_slot` 失效、budget、非 memory 路径不变等均未覆盖；GPU 用例 NOT RUN |

**结论**：方向（SGLang 原生宿主、MemT 只读、版本戳）是对的，但**装载入口没有走完 MemT 的 session 协议，request 钩子挂错了层，更新过程只是"可整体替换"而非"解耦"**。本设计 §4 / §5.5 / §6 分别给出这三点的修正，且不改 MemT。

---

## 11. 范围声明

- MemT 只作为**只读依赖**被 import（白名单 §6.4），其 `SessionService` / `WorkerSessions` / `StatePool` / `MemoryRuntime` / 事务 / receipt / fence / publish 语义**原样复用**，这正是"复用 MemT 的设计"。
- 不做：改 MemT 源码、新建平行管理器、把 MemT State 塞进 MambaPool、把 GDN kernel 搬进 `HybridLinearAttnBackend`、为抽象拆散已有融合 kernel、把 retract 当永久 abort、在 Request Finish 重复 `advance()`、为集成而启用普通 radix cache。
- 本轮是**设计**，不是补丁；实施前先按 §7 逐文件核对真实 checkout 与调用者，再按 §9 顺序落地。

---

## 附录：证据索引（已核实，供实施时逐条复核）

**MemT 只读侧**（`MemT-1.0-main/inference/memt_sglang/`，与 `_pristine_memt` 逐字节一致）
- rid：`protocol/requests.py:17-53`（`MemoryRequest` / `from_rid` / `is_memt_rid`）；payload 与 `session_params` 约束 `:56-116`。
- session 装载：`runtime/service.py:222-275`（`_create`）、`runtime/control.py:105-118`（`_create`）、`runtime/worker_sessions.py:47-54`、`runtime/state.py:75-90`（`ensure`）、`runtime/kv.py:22-32`（`open_kv` → `SessionController.open(streaming=True)`）。
- session 卸载：`runtime/control.py:203-208`、`runtime/kv.py:51-63`、`runtime/worker_sessions.py:190-209`。
- request：`runtime/service.py:435-479`（`prepare`）、`:481-529`（`finish`，含 `kv.inflight` 轮询）、`runtime/worker_sessions.py:98-127`（`prepare` / `advance`）、`:129-162`（`fence` / `publish`）。
- forward：`runtime/plan.py:22-73`（`StepPlan.from_batch`，拒绝 commit 在 decode / 有 prefix / 长度不符）、`runtime/executor.py:32-45`（`begin`）、`:47-144`（`run_layer` / `_run_prepared`，只要求 `packed` 鸭子类型）、`:195-212`（`finish` → `advance`）。
- 更新过程：`models/qwen/layer.py:115-210`、`:174-210`（`packed` / `packed_query_slots`）、`models/qwen/ops/packed.py`、`models/qwen/ops/_triton/state.py:31-116`（`S ← Diag(2^g)S + kgᵀv_new`）、`models/qwen/integration.py:48-96`（`_prepare` → `runtime.run_layer(index, hidden, output, layer.memt)`；`_inject` 残差融合）。
- 矩阵状态：`(1, num_heads, head_dim, head_dim)` FP32，每层一个（`models/qwen/config.py:62-67`、`runtime/state.py:44-51`）。

**SGLang 侧**（`sglang-0.5.16/python/sglang/srt/`）
- session：`session/session_controller.py:366-469`（`open` / `_close` / `on_session_closed` / `maybe_reap`）、`session/streaming_session.py:52-128`（`SessionSlot.save_from_req` / `restore_to_req`）、`:158-178`（版本戳）、`:220-253`（`find_active_slot` 版本拒绝）、`:311-368`（park）、`:430-467`（`release_session`）。
- request / KV：`managers/scheduler.py:2079-2087`（准入）、`:3001`（`init_next_round_input`）、`:3581-3614`（`process_batch_result`）、`:4057-4195`（abort）、`:3156-3247`（retract）；`managers/schedule_batch.py:1180-1294`（`match_prefix`）、`:2148-2420`（`prepare_for_extend`）、`:1512-1554`（`reset_for_retract`）；`mem_cache/allocation.py:252-291`（`alloc_req_slots`）、`:303-403`（`alloc_for_extend`）；`mem_cache/common.py:131-174`（**`release_kv_cache` 唯一漏斗**）、`:98-128`；`managers/scheduler_components/batch_result_processor.py:241,906`。
- hybrid / mamba：`mem_cache/memory_pool.py:1102-1481`（`HybridReqToTokenPool` / `free_mamba_cache`）、`mem_cache/allocator/mamba.py:74-91`、`layers/attention/hybrid_linear_attn_backend.py:818-1056`。
- 分配 / 入口：`model_executor/model_runner.py:733-762`（`alloc_memory_pool`）、`entrypoints/http_server.py:2399-2444`（`/memt/*` 挂载）、`managers/tokenizer_control_mixin.py:132-144,857-889`（结果分发 / open-close session）。
