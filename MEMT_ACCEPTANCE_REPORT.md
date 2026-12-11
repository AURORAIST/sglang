# MemT × SGLang —— 生命周期验收报告

基线：`sglangtrae` @ `97ab6b7` + 四处定点修复（fail-closed、控制面会话挂载、审计/跨 rank 回声、Session Open 回滚）
验收目标：证明 Session / Request / Turn / Publish / KV / Mamba Slot 的生命周期闭环。

## 1. 当前结论

| 项目 | 状态 |
| --- | --- |
| 八条 GPU 验收（T1–T8） | **未运行** |
| Linux + GPU 环境 | **不可用**：本机 Windows，`import sglang` 失败（POSIX `resource`） |
| CPU 单测 `test/registered/unit/memory` | 39 passed（**不是**验收证据） |
| 验收测试可收集、可执行 | 是：`pytest test/memt -v`，缺环境时按原因 skip |

## 2. 本轮新增的两个能力

### 2.1 只读审计端点 `GET /memt/audit`

T4/T6 需要的"Alloc/Free 计数、当前已分配、Session 持有、Request 持有"现在有了只读入口。
实现走已有的 `GetInternalStateReq` 通道，使用独立前缀 `memt-audit-v1:`，**不进入 MemT 的
`worker_control`**，因此没有任何 MemT 侧改动。

响应（每个 DP rank 一份）：

```json
{"ranks": [{
  "rank": 0,
  "sessions": {"attached": ["s1"], "published": {"s1": 1},
               "pending_commit": [], "publishing": []},
  "kv":    {"total": 65536, "available": 61000},
  "mamba": {"total": 512, "available": 500, "in_use": 12,
            "session_slots": 8, "req_slots": 4}
}]}
```

守恒式（测试直接断言）：`mamba.in_use == mamba.session_slots + mamba.req_slots`。
`session_slots` 来自 `StreamingSession.session_held_mamba_slots(active_pool_idxs)`，
`req_slots` 来自 running batch 里 req 持有的 `mamba_pool_idx` 与 ping-pong buffer。
两者按 `active_pool_idxs` 划分，因此同一 slot 不会被两侧重复计数。

### 2.2 Publish 的跨 rank 一致性（回声 + 完成屏障）

事实核对：MemT 的 `SessionService` 把会话绑定到**单个 rank**（`state.rank`），publish 只发往该 rank。
所以"每个 rank 都 publish 同一份 memory"不成立，也不该成立。真正会不一致的是 **KV**：
任何 rank 都可能为同一 `session_id` 留下 streaming slot。

实现：

1. 每个 rank 维护 `published[session_id]` 计数，`note_publish`（本 rank publish）与
   `echo_publish`（他 rank 广播）都 +1，并把新版本写进 streaming cache 的 `memory_versions`；
   旧 slot 在 `find_active_slot` 版本不符时被 `discard_slot` 回收。
2. tokenizer 侧拦截 publish 的成功回执：向其余所有 rank 发送 `publish_echo` 并 **await 全部 ack**，
   之后才把回执交给 MemT 的 channel。也就是说客户端收到 publish 成功时，所有 rank 的旧 KV 都已失效。
3. 回声失败只记录日志、不放行：publish 本身已经成功，失败方向是"某 rank 仍持旧 KV"，
   该 rank 的自身门控仍会拒绝请求，不会读到旧状态。

这不是"publish 前置屏障"——前置屏障会在 MemT 按 rank 顺序下发时死锁，已避免。

## 3. 静态审计发现与处置

| 编号 | 发现 | 处置 |
| --- | --- | --- |
| A | `retire` 的 fence 失败只记日志，可能放行下一轮 | **已修**：commit 类失败进入 `pending_commit`（fail closed），单测覆盖 |
| B | 失效 slot 覆盖前未回收 KV/Mamba/tree lock | **已修**：`discard_slot` + `_reclaim_stale_slot`；双释放由基线 `free_mamba_cache` 的断言兜底；真实性由 T4/T5/T6 取证（未运行） |
| C | DP 跨 rank publish 无屏障 | **已修**：回声 + 完成屏障、per-rank `published` 计数；由 T8 取证（未运行） |
| D | 控制面 `create` 建会话不经过 `open_session`，记忆态未挂载 | **已修**：`on_session_opened` 对称钩子，单测覆盖 |
| E | 原生 Session 已建、记忆 attach 失败时会留下"有原生无记忆"的半成品会话 | **已修**：钩子改为失败即抛，`SessionController.open` 捕获后删除已建会话并返回 `success=False`；`attach` 另对"create 回执丢失"做 best-effort `close` 回滚。单测 `test_attach_failure_propagates_so_the_open_can_roll_back` |

## 4. 验收用例与判定条件

| 编号 | 文件 | 判定条件 | 状态 |
| --- | --- | --- | --- |
| T1 | `test_memt_session_lifecycle.py` | 连续两轮 query 成功；`has_memory`；`kv.resident` 且 `cached_tokens > 0` | 未运行 |
| T2 | `test_memt_commit_publish.py` | commit 后 query 被拒（"not published"）；publish 后成功 | 未运行 |
| T3 | `test_memt_commit_publish.py` | abort 后 `has_memory`/`transaction` 不变，无需 publish 即可读 | 未运行 |
| T4 | `test_memt_mamba_reclaim.py` | 5 轮 abort 后事务 IDLE、可读、`in_use == session + req`、`pending_commit` 空 | 未运行 |
| T5 | `test_memt_commit_publish.py` | publish 后 `kv.cached_tokens == 0`、`resident == False`；重建后 > 0 | 未运行 |
| T6 | `test_memt_session_lifecycle.py` | close/评 reap 后 `attached` 不含该会话、`mamba.available` 回到基线、守恒成立 | 未运行 |
| T7 | `test_memt_mamba_reclaim.py` | 两会话事务号/`req_pool_idx` 不同，互跑后各自状态保持 | 未运行 |
| T8 | `test_memt_dp_consistency.py` | 恰好一个 rank 持有 memory；**所有 rank** 的 `published[session] ≥ 1`；6 次 query 全成功；未 publish 时 4/4 被拒 | 未运行（需 ≥2 GPU） |

## 5. 运行方式（Linux + GPU）

```bash
export MEMT_ACCEPTANCE_MODEL=/path/to/memt-model          # 必填，缺省则 skip
export MEMT_ACCEPTANCE_SNAPSHOT_IDENTITY=...              # 用快照断言时需要
export MEMT_ACCEPTANCE_MEMORY_ENCODING=qwen-text-raw-v1
export MEMT_ACCEPTANCE_DP=1                               # T8 需要 ≥2 GPU
export MEMT_ACCEPTANCE_MEM_FRACTION=0.6

pytest sglang-0.5.16/test/memt -v
```

服务端固定参数：`--disable-radix-cache --enable-streaming-session --chunked-prefill-size -1`。
`SGLANG_EXTERNAL_MODEL_PACKAGE`、`MEMT_STATE_DIRECTORY` 由 fixture 注入。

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
5. **publish 回声超时**（60s）只告警不阻断；若某 rank 在窗口内失联，该 rank 的旧 KV 只能靠
   自身门控阻止被读，不会导致读到旧状态，但会留下待回收资源直到会话关闭。

## 7. 本阶段改动清单

| 文件 | 改动 |
| --- | --- |
| `srt/memory/mount.py` | fail-closed retirement、`on_native_opened`、`published` 计数、`echo_publish`、`audit` |
| `srt/memory/control.py` | `AUDIT_PREFIX`、`audit_state`、`publish_echo`、`call_rank`、`/memt/audit` 路由、回声屏障 |
| `srt/session/session_controller.py` | `on_session_opened` 观察钩子；钩子失败时删除已建会话并返回 `success=False` |
| `srt/entrypoints/http_server.py` | 挂载时传入 tokenizer manager |
| `srt/managers/scheduler.py` | 接线 `on_session_opened` |
| `test/memt/*` | T1–T8 + fixture + 审计断言 |
| `test/registered/unit/memory/*` | 新增 5 个单测（fail-closed、控制面挂载、回声失效、审计字段、open 回滚） |
| `MEMT_ACCEPTANCE_REPORT.md` | 本报告，已随代码提交到 `sglangtrae` |

未触碰 `main`，未修改 MemT 源码，未做无关重构。
