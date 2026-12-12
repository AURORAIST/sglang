# MemT GPU 槽位懒分配与驻留管理（已移植）

来源：`https://github.com/AURORAIST/sglang` 分支 `pr1-lazy-gpu-slots`，提交 `feadbb49`，基线 `218c1989`（与本仓库已推送提交一致）。

## 一、这套方法做了什么

把 MemT 的会话状态从"每个会话创建时就在 GPU 上占一个 Published 槽位"改成三层策略：

1. **懒分配**：`create_session` 只登记逻辑会话，首次真正读/写记忆时才分配 GPU 槽位。
2. **GPU / DRAM 两级驻留**：Published 状态可在显存与主机内存之间迁移，冷会话让出 GPU。
3. **空闲驱逐**：GPU Published 槽位紧张时，按 LRU 驱逐空闲会话到 DRAM。
4. **槽位代际（generation）+ 租约（lease）**：防止过期句柄与在途请求期间被回收。

新增模块：`runtime/residency.py`、`host_state.py`、`transfer.py`、`eviction.py`、`policy.py`。
改写模块：`runtime/state.py`（SlotHandle/allocate/pin/promote）、`worker_sessions.py`（懒分配与释放延迟）、`allocation.py`、`control.py`、`service.py`、`mount.py`、`protocol/*`、`session/session_controller.py`。

移植方式：对 18 个文件做逐字节对齐（换行归一后与分支完全一致）。

## 二、超参数开关

| 变量 | 取值 | 默认 | 作用 |
|---|---|---|---|
| `MEMT_SLOT_POLICY` | `lazy` / `baseline` | `lazy` | **总开关**：启用新方法还是回到 MemT 原基线 |
| `MEMT_MAX_GPU_PUBLISHED_SLOTS` | 1..N | 逻辑会话数 | lazy 下 GPU 上最多同时驻留多少个 Published 槽位 |
| `MEMT_MAX_HOST_STATE_BYTES` | ≥0 | 0 | lazy 下 DRAM 驻留池容量；为 0 则关闭两级驻留 |
| `MEMT_AUTO_EVICT` | 0/1 | 0 | lazy 下空闲会话自动驱逐；需主机池 > 0 才生效 |

行为差异：

| 维度 | `baseline` | `lazy`（默认） |
|---|---|---|
| 槽位分配时机 | `create_session` 立即分配 | 首次使用才分配 |
| 每会话 GPU 槽位 | 恒定 1 个 | 按需，可为 0 |
| DRAM 驻留 | 关闭 | 受 `MEMT_MAX_HOST_STATE_BYTES` 控制 |
| 自动驱逐 | 关闭 | 受 `MEMT_AUTO_EVICT` 控制 |
| `capabilities()` | `host_residency=false`、`auto_eviction=false` | 按环境变量上报 |

`baseline` 分支下 `host_capacity_bytes()` 强制返回 0、`gpu_published_slots()` 强制返回逻辑会话数，因此驻留/驱逐整体不激活，等价于移植前的 MemT 行为。

代码位置：开关定义在 [config.py](file:///home/lxy/infra/1211/1211/sglang-0.5.16/python/sglang/srt/memory/runtime/config.py#L73-L105)，基线分支的即时分配在 [worker_sessions.py](file:///home/lxy/infra/1211/1211/sglang-0.5.16/python/sglang/srt/memory/runtime/worker_sessions.py#L68-L90)。

## 三、验证

```bash
cd /home/lxy/infra/1211/1211/sglang-0.5.16
PY=/home/lxy/infra/1211/.venvs/memtsglang/bin/python

# 新方法（默认）
$PY -m pytest -q test/registered/unit/memory            # 141 passed, 3 skipped

# 回到基线
MEMT_SLOT_POLICY=baseline $PY -m pytest -q test/registered/unit/memory
                                                        # 109 passed, 35 skipped
```

基线运行时，三个 lazy 专属测试模块（`test_lazy_state_slots.py`、`test_residency_coordination.py`、`test_auto_eviction.py`）按 `MEMT_SLOT_POLICY` 自动跳过，其余用例全绿，证明核心记忆路径无回归。

新增 [test_slot_policy_switch.py](file:///home/lxy/infra/1211/1211/sglang-0.5.16/test/registered/unit/memory/test_slot_policy_switch.py) 覆盖开关本身：默认值、基线强制满槽位、基线屏蔽主机池、越界参数校验、非法取值。

`test/registered/unit` 其他目录存在与本改动无关的收集错误（缺 `nixl`、`sglang.srt.managers.*` 解析异常），属环境既有问题。

## 四、未移植的部分

- `test/memt/test_memt_residency.py`、`test/memt/conftest.py`、`test/memt/README.md`：需要真实 GPU 的验收用例。
- `.github/workflows/memt-residency-gloo.yml`：上游 CI 配置。

需要真机验收时再从分支取这三处，避免现在引入无法执行的测试。

## 五、与放置账本的关系

`MEMT_MAX_GPU_PUBLISHED_SLOTS`、`MEMT_MAX_HOST_STATE_BYTES`、`MEMT_AUTO_EVICT` 正是放置策略在服务端的可调旋钮；`packages/memt-ledger` 的 `kv` 层成本与驱逐事件可以由此埋点，两者后续在同一条 trace 上对齐。
