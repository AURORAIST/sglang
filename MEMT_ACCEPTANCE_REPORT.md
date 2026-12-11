# MemT × SGLang —— 生命周期验收报告

基线：`sglangtrae` @ `97ab6b7` + 四处定点修复（fail-closed、控制面会话挂载、审计/跨 rank 回声、Session Open 回滚）
验收目标：证明 Session / Request / Turn / Publish / KV / Mamba Slot 的生命周期闭环。

## 1. 当前结论

| 项目 | 状态 |
| --- | --- |
| 八条 GPU 验收（T1–T8） | **未运行** |
| Linux + GPU 环境 | **不可用**：本机 Windows，`import sglang` 失败（POSIX `resource`） |
| CPU 单测 `test/registered/unit/memory` | 53 passed（**不是**验收证据） |
| 验收测试可收集、可执行 | 是：`pytest test/memt -v`，缺环境时按原因 skip |

## 2. 本轮新增的两个能力

### 2.1 只读审计端点 `GET /memt/audit`

T4/T6 需要的"Alloc/Free 计数、当前已分配、Session 持有、Request 持有"现在有了只读入口。
实现走已有的 `GetInternalStateReq` 通道，使用独立前缀 `memt-audit-v1:`，**不进入 MemT 的
`worker_control`**，因此没有任何 MemT 侧改动。

响应（每个 DP rank 一份，需要 `x-memt-audit-token`，与服务端 `MEMT_AUDIT_TOKEN` 一致；
未设置该环境变量时路由不存在）：

```json
{"ranks": [{
  "rank": 0,
  "sessions": {"attached": ["s1"], "published": {"s1": 1},
               "pending_commit": [], "publishing": []},
  "kv":    {"total": 65536, "available": 61000, "in_use": 4536,
            "session_tokens": 3072, "req_tokens": 0, "cache_tokens": 0,
            "unknown_tokens": 1464},
  "mamba": {"total": 512, "available": 500, "in_use": 12,
            "session_slots": 8, "req_slots": 4}
}]}
```

守恒式（测试直接断言）：`mamba.in_use == mamba.session_slots + mamba.req_slots`。
KV 侧给出归属分解 `session_tokens / req_tokens / cache_tokens / unknown_tokens`：
启用 radix 共享时 `cache_tokens` 与 `unknown_tokens` 返回 `null`（无法归属就不声称守恒）。
Lazy Mamba 的 ping-pong buffer 用 `-1` 表示未分配，`session_slots` 与 `req_slots`
现在都按 `(buffer != -1)` 计数，与 `_free_slot_mamba` 的释放口径一致（[counts.py](file:///d:/code/%E5%A4%A7%E6%A8%A1%E5%9E%8B/1211/sglang-0.5.16/python/sglang/srt/memory/counts.py)）。

### 2.2 Publish 的跨 rank 一致性（回声 + 完成屏障）

事实核对：MemT 的 `SessionService` 把会话绑定到**单个 rank**（`state.rank`），publish 只发往该 rank。
所以"每个 rank 都 publish 同一份 memory"不成立，也不该成立。真正会不一致的是 **KV**：
任何 rank 都可能为同一 `session_id` 留下 streaming slot。

实现：

1. 每个 rank 维护 `published[session_id]` 计数。publish 成功后 `execute_control` 把
   `published_version` 放进回执；`echo_publish(session, version)` 取 `max(本地, 目标)`，
   单调不回退，并把新版本写进 streaming cache 的 `memory_versions`，旧 slot 随即被
   `discard_slot` 回收。
2. **状态机**：`note_publish` 只做"升版本 + 进入 `invalidation_pending`"，并不放行；
   `confirm_invalidation` 收到后才清除。准入在 `publishing`、`pending_commit`、
   `invalidation_pending` 三者任一命中时都拒绝。
3. tokenizer 侧拦截 publish 成功回执：交给 `_echo_and_confirm`，逐 rank 发
   `publish_echo` 并**校验返回版本 == 目标版本**，全部通过后向 owner 发
   `publish_confirm`，最后才 `channel.receive(message)`。
4. 任一 rank 超时/异常/版本不一致：回执 `ok=False`，owner **停留在
   `invalidation_pending`**（不回到 READY）；恢复方式是
   `POST /memt/invalidation/confirm?session=...`，只重试失效、不重跑 MemT 事务
   （Memo：已发布的 transaction 已被 MemT 删除，重发 publish 无意义）。
5. 远端 `publish_echo` 与 `publish_confirm` 走 `_run_audit_control`：与 MemT 控制同样的
   `forward_stream.synchronize()` + 流上下文，并 abort 该会话在该 rank 上仍在跑的请求——
   用旧状态算出的行不允许在版本切换后落地。
6. `dp_size == 1` 时循环为空但仍会 `publish_confirm`；无 event loop 且 `dp_size > 1` 时
   直接 `ok=False`，不再交付假成功；同一 rid 只交付一次（`finally`）。

这不是"publish 前置屏障"——前置屏障会在 MemT 按 rank 顺序下发时死锁，已避免。

## 3. 静态审计发现与处置

| 编号 | 发现 | 处置 |
| --- | --- | --- |
| A | `retire` 的 fence 失败只记日志，可能放行下一轮 | **已修**：commit 类失败进入 `pending_commit`（fail closed），单测覆盖 |
| B | 失效 slot 覆盖前未回收 KV/Mamba/tree lock | **已修**：`discard_slot` + `_reclaim_stale_slot`；双释放由基线 `free_mamba_cache` 的断言兜底；真实性由 T4/T5/T6 取证（未运行） |
| C | DP 跨 rank publish 无屏障 | **已修**：回声 + 完成屏障 + 版本一致性校验、per-rank `published` 计数；由 T8 取证（未运行） |
| D | 控制面 `create` 建会话不经过 `open_session`，记忆态未挂载 | **已修**：`on_session_opened` 对称钩子，单测覆盖 |
| E | 原生 Session 已建、记忆 attach 失败时会留下"有原生无记忆"的半成品会话 | **已修**：钩子改为失败即抛，`SessionController.open` 捕获后删除已建会话并返回 `success=False`；`attach` 另对"create 回执丢失"做 best-effort `close` 回滚 |
| F | publish 回声用 `create_task` 启动后立即交付回执，屏障实际不存在 | **已修**：回执由 `_echo_and_confirm` 在全部 rank 确认后交付，失败则 `ok=False` |
| G | `memt-audit-v1:` 未进入 `dispatch_memory_control`，审计请求落到普通分支 | **已修**：`routes_memory_control()` 同时识别两种前缀，`dispatch_control` 内再分流 |
| H | Lazy Mamba 的 `-1` 被当成已分配 slot，审计虚高 | **已修**：`counts.count_buffer_slots` 统一按 `(buffer != -1)` 计数，与释放路径同口径；单测覆盖三种 buffer 状态 |
| I | 远端 `publish_echo` 不经过 forward stream 同步 | **已修**：`_run_audit_control` 与 MemT 控制走同一同步（`stream.synchronize()` + `torch.cuda.stream`），并在 `invalidation_pending` 期间 abort 该会话正在跑的请求 |
| J | publish 成功但回声失败后，owner 已经解除门控 | **已修**：新增 `invalidation_pending` 状态；publish 成功只升版本并进入该状态，必须收到 `publish_confirm` 才放行；失败停留在该状态（fail-closed），并提供 `POST /memt/invalidation/confirm` 独立重试失效（不再重跑 MemT 事务） |
| K | 跨版本请求把旧状态算出的 KV 存成新版本 | **已修**：准入时记录 `admission_versions[rid]`，完成时若版本已变则丢弃该请求的 KV 并回收到 allocator，不缓存 |
| L | 无 event loop 且 `dp_size > 1` 时直接交付成功回执 | **已修**：该分支改为 `ok=False`（fail-closed）；仅 `dp_size == 1` 直接交付 |
| M | `/memt/audit` 用 `Any` 声明参数、且可能因 capabilities 已存在而永不安装 | **已修**：改用 `fastapi.Request`；两个路由各自独立幂等，且在 capabilities 提前返回之前安装 |
| N | Echo 的 fence 只搜 `running_batch`，漏掉 `last_batch` / `running_mbs` / `mbs` / 等待队列 | **已修**：按 `Scheduler.abort_request` 的同一口径枚举（`pp_size==1` 用 running+last，否则用 microbatch 列表），并覆盖 `waiting_queue` |
| O | 跨版本分支只 `release_session`，未交接请求自身的 KV、未清请求引用、未收尾 session | **已修**：先把请求的 native 状态交给 slot（必要时先丢弃别人的 slot），`release_session` 只释放一次；随后 `_detach_native_state(req)`，并按终态调用 `finish_req` / `abort_req` |
| P | `_record_admission` 直接取 `tree_cache`，嵌套 cache 下记录不到；终态请求的记录不清理 | **已修**：统一走 `_streaming_cache()`；`retire()` 的 finally 里 `_forget_admission(rid)`，覆盖 abort / 排队取消 |
| Q | `_run_audit_control` 操作后缺少再次 `stream.synchronize()` | **已修**：与 `execute_control` 一致的前后同步，避免释放未排空就回 ACK |
| R | Echo 的 fence 未覆盖 `scheduler.chunked_req`（它在所有 batch 之外） | **已修**：单独枚举并 abort；单测覆盖 running/last/waiting/chunked 与 PP microbatch |
| S | PD Disaggregation 下 publish 门控无法覆盖跨 rank 转移队列 | **已明确拒绝**：`apply_server_defaults` 在启动期对记忆模型直接报错，而不是默认"没有这类请求" |
| T | 等待 grammar 编译的请求在 `grammar_manager.grammar_queue` 里，不属于任何 batch，也不一定在 waiting queue | **已修**：fence 一并枚举该队列（过滤 finished / 他会话 / 重复 rid），统一走 `abort_request`；单测覆盖 |

## 4. 验收用例与判定条件

| 编号 | 文件 | 判定条件 | 状态 |
| --- | --- | --- | --- |
| T1 | `test_memt_session_lifecycle.py` | 连续两轮 query 成功；`has_memory`；`kv.resident` 且 `cached_tokens > 0` | 未运行 |
| T2 | `test_memt_commit_publish.py` | commit 后 query 被拒（"not published"）；publish 后成功 | 未运行 |
| T3 | `test_memt_commit_publish.py` | abort 后 `has_memory`/`transaction` 不变，无需 publish 即可读 | 未运行 |
| T4 | `test_memt_mamba_reclaim.py` | 5 轮 abort：事务 IDLE、可读、守恒、`session_slots` 与轮初**完全相等**、`req_slots == 0`、门控为空 | 未运行 |
| T5 | `test_memt_commit_publish.py` | publish 后 `kv.cached_tokens == 0`、`resident == False`；重建后 > 0 | 未运行 |
| T6 | `test_memt_session_lifecycle.py` | close 与 TTL reap 后：`attached`/`published` 均不含该会话、`mamba.available` 回基线、守恒成立 | 未运行 |
| T7 | `test_memt_mamba_reclaim.py` | 两会话事务号/`req_pool_idx` 不同，互跑后各自状态保持 | 未运行 |
| T8 | `test_memt_dp_consistency.py` | 恰好一个 rank 持有 memory；所有 rank 的 `published[session]` **严格等于** owner 版本；6 次 query 全成功；未 publish 时 4/4 被拒 | 未运行（需 ≥2 GPU） |

## 5. 运行方式（Linux + GPU）

**只需安装/启动 SGLang**，不再需要 `pip install memt-sglang`，也不需要单独启动 MemT 服务：
运行时已随 SGLang 一起分发在 `python/memt_sglang/`（上游 `MemT-1.0-main/inference/memt_sglang`
的原样副本，未做任何改动，便于日后整体同步）。`python/pyproject.toml` 的
`[tool.setuptools.packages.find]` 会自动把它打进 wheel。

```bash
export MEMT_ACCEPTANCE_MODEL=/path/to/memt-model          # 必填，缺省则 skip
export MEMT_ACCEPTANCE_SNAPSHOT_IDENTITY=...              # 用快照断言时需要
export MEMT_ACCEPTANCE_MEMORY_ENCODING=qwen-text-raw-v1
export MEMT_ACCEPTANCE_DP=1                               # T8 需要 ≥2 GPU
export MEMT_ACCEPTANCE_MEM_FRACTION=0.6
export MEMT_AUDIT_TOKEN=memt-acceptance                    # 审计端点开关（未设则路由不存在）

pytest sglang-0.5.16/test/memt -v
```

服务端固定参数：`--disable-radix-cache --enable-streaming-session --chunked-prefill-size -1`。
`SGLANG_EXTERNAL_MODEL_PACKAGE`、`MEMT_STATE_DIRECTORY` 由 fixture 注入。

启动期硬性拒绝（不是告警）：缺 `--disable-radix-cache`、以及任何 PD Disaggregation 配置。
原因：publish 门控只覆盖本 rank 的请求，PD 会把请求交给别的 rank，门控无法覆盖转移队列。

### 验证矩阵（必须分别执行，不能互相替代）

| 运行环境 | 覆盖内容 |
| --- | --- |
| 单卡、无 overlap | T1–T7 |
| 单卡 + `--enable-overlap-schedule` | T1–T7（`last_batch` 路径） |
| `--dp-size 2` | T8 |
| `--pp-size 2` | T1–T7（`running_mbs`/`mbs` 路径） |

## 6. 仍然存在的缺口（诚实列出）

1. **没有 alloc/free 的累计调用次数**：`/memt/audit` 给的是总量与持有者
   （`total/available/in_use/session_slots/req_slots`），足以判断"泄漏"与"守恒"，
   但不等于 alloc/free 调用计数；后者需要在 allocator 里加计数器（属可观测性插桩，本阶段未做）。
   双释放由基线 `free_mamba_cache` 的 `assert mamba_index is not None` 直接兜底（会抛错而非静默破坏）。
2. **DP 仍无法逐 rank 定向取证**：T8 现在能从 `/memt/audit` 拿到每个 rank 的
   `published/pending_commit/attached`，并断言"恰好一个 rank 持有 memory、所有 rank 都已应用 publish"；
   但 HTTP 无法指定 rank，若要逐 rank 精确取证仍需逐 rank 端口或日志采集。
3. **`kv.available` 不是严格守恒**：分页 allocator 会保留整页，回收后 `available` 可能以页为单位变化，
   所以 T5/T6 断言"回到基线 + 守恒"，而不是逐 token 相等。
4. **CUDA Graph slot 所有权、混批隔离**未单独取证，只由 T4/T7 的守恒与会话级结论间接覆盖。
5. **失效重试由运维/客户端触发**：回声失败时 owner 停在 `invalidation_pending`，需调用
   `POST /memt/invalidation/confirm`（token 保护）重试；SGLang 不做后台自动重试，
   也不自动回滚已发布的 memory。

## 7. 本阶段改动清单

| 文件 | 改动 |
| --- | --- |
| `srt/memory/mount.py` | fail-closed retirement、`on_native_opened`、`published` 计数、`echo_publish(version)`、`audit` |
| `srt/memory/counts.py` | 新增：slot 计数规则的唯一来源（Lazy `-1` 与普通 buffer 同口径） |
| `srt/memory/control.py` | 审计路由（`Request` 类型、独立幂等、token）、`invalidation/confirm`、publish 版本屏障、`_run_audit_control`（forward stream 同步 + fence） |
| `srt/session/session_controller.py` | `on_session_opened` 钩子；钩子失败时删除已建会话并返回 `success=False` |
| `srt/session/streaming_session.py` | `session_held_mamba_slots` 按 `counts` 规则计数；`admission_versions` 使跨版本请求的 KV 被丢弃而非误缓存，并正确交接/释放/收尾 |
| `srt/entrypoints/http_server.py` | 挂载时传入 tokenizer manager |
| `srt/managers/scheduler.py` | 接线 `on_session_opened`；`dispatch_memory_control` 接受两种前缀 |
| `test/memt/*` | T1–T8 + fixture + 审计断言（T4 逐轮前后对比、T6 TTL 审计、T8 版本严格相等） |
| `test/registered/unit/memory/*` | 新增 11 个单测（fail-closed、控制面挂载、回声失效、审计字段、open 回滚、lazy 计数、前缀路由、invalidation 门控、admission 版本记录、fence 范围含 grammar 队列） |
| `MEMT_ACCEPTANCE_REPORT.md` | 本报告，已随代码提交到 `sglangtrae` |
| `python/memt_sglang/` | 新增：MemT 推理运行时的**原样副本**（118 个源文件 + `_vendor/fla`），使 SGLang 独立启动；不含 MemT 的独立服务入口 |

未触碰 `main`，未修改 MemT 源码，未做无关重构。
