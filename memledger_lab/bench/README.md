# WildChat × MemT Nano 多租户实验

解压后进入 `wildchat_bench` 目录运行下方命令，使用 Python 3.11 或更新版本。客户端通过 HTTP 访问项目内置了 MemT 的 SGLang 0.5.16，模型进程和压测进程可以使用各自的 Python 环境。完整模型权重和修改过的 SGLang 由推理服务器提供。

目录结构：数据集接入在 `../dataset/`（registry/download/prepare/mixed），统一超参与整体流程是 `../params.py`、`../versions.py`、`../pipeline.py`；回放引擎、探针与测试在 `python/`，shell 入口（`start_nano.sh`、`bench_shadow.sh`、matrix）在 `scripts/`。轨迹数据统一位于代码树外的 `/home/lxy/infra/1211/dataset/traces/`，可用 `MEMT_TRACE_ROOT` 覆盖。下方示例都在 `bench/` 目录执行，Python 入口写成 `../pipeline.py`、`../dataset/<脚本>.py`；单元测试在 `memledger_lab/` 下执行 `python -m pytest bench/tests`。

## 1. 先离线验证

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**服务器轻量包 `wildchat_bench_server.zip`** 自带代码和说明。默认读取 `/home/lxy/infra/1211/dataset/WildChat-1M` 及其子目录中的 Parquet 文件。将下方 `MODEL` 替换为服务器上的 Nano 模型目录。先生成 500 条轨迹便可运行单元测试、probe 和 small。需要正式实验时再生成 5,000 条。

```bash
MODEL=/models/MemT-1.0-Nano
TRACE_ROOT="${MEMT_TRACE_ROOT:-/home/lxy/infra/1211/dataset/traces}"
python -m pip install -r requirements-prep.txt
python ../dataset/prepare.py --model "$MODEL" --count 500 --out "$TRACE_ROOT/nano500"
python ../dataset/prepare.py --model "$MODEL" --count 5000 --out "$TRACE_ROOT/nano5000"
```

两套轨迹已放在共享数据集目录 `dataset/traces/`；如果该目录已有 `nano500` 和 `nano5000`，可以跳过上述分词步骤。

```bash
python -m unittest discover -s bench/tests -v
python ../pipeline.py plan --trace "$TRACE_ROOT/nano5000" --profile main --waves 1 --bursts 6 --out results/plan
```

测试使用本机临时 HTTP 服务，验证会话隔离、丢失发布回执、断流、合并帧、负对照、24 租户回放与配对统计。`plan` 只生成时间表。所有命令的 `--out` 指向新目录，重复试验请更换目录名。运行前检查轨迹 SHA-256。

## 2. 连接推理服务器

已有服务时直接执行第 3 节。新起服务时，在 Linux CUDA 服务器的 **SGLang 环境** 中执行以下命令。使用项目修改版的 SGLang，需包含 `sglang.srt.memory.runtime` 和 `sglang.srt.models.memt`。示例按 Nano BF16、TP2、单副本配置，模型目录应包含配套配置、分词器和全部权重。

```bash
python -c "import sglang.srt.memory.runtime as m; print(m.__file__)"
bash scripts/start_nano.sh /models/MemT-1.0-Nano
```

脚本默认监听 127.0.0.1:30000，可设置 `HOST_IP`、`MEMT_PORT`、`TP_SIZE`、`MEM_FRACTION` 或在模型路径后传入额外的 SGLang 参数。默认逻辑会话和并行事务上限各 40，预填充上限 24,576，KV token 预算 65,536。按实际显存、KV 与 Mamba 池容量调整。需要测槽位回收时，在服务端启动前和客户端运行前将 `MEMT_AUDIT_TOKEN` 设成相同值。服务启用 API 密钥时，客户端从 `SGLANG_API_KEY` 读取。

## 3. 验收后再压测

在客户端环境中执行。远程运行请把 URL 改为可达的服务地址。

```bash
URL=http://127.0.0.1:30000
python ../pipeline.py probe --url "$URL" --trace "$TRACE_ROOT/nano500" --out results/probe
python ../pipeline.py run --url "$URL" --trace "$TRACE_ROOT/nano500" --out results/small
python ../pipeline.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile main --out results/shared
python ../pipeline.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile main --only quiet-00 --out results/isolated
python python/report.py results/shared --isolated results/isolated
```

- `probe` 使用两个不同的已写入会话和一个空会话，提相同的问题，验证发布、回滚后的版本与召回、跨租户串读、KV 驻留、发布后旧 KV 失效和覆写。设置审计令牌后，比较关闭前后可观测的池占用，建议独占服务执行。未配置审计令牌时明确记录跳过。
- `small` 为 5 租户、6 会话（2 低频单会话 + 1 中频单会话 + 1 高频三会话 + 1 延迟单会话，每批 6 条轨迹）。`main` 每批 24 个租户、40 个会话：12 个低频单会话租户、8 个高频三会话租户、4 个延迟提交单会话租户，每批消费 40 条轨迹。`multi40` 是多租户形态：40 个租户、每租户 **1** 个会话（24 低频 + 16 高频），每批 40 条轨迹，125 批正好 5,000 条、每租户 125 条，并发数等于租户数。每批重新创建会话，按计划并发回放，同一会话严格串行。每个租户在服务端按 `tenant_id` 归集，每个会话有独立记忆。默认一批。5,000 条全量：`multi40` 用 `--profile multi40 --waves 125`，`main` 用 `--profile main --waves 125`（125 × 40 = 5,000）。
- `contend` 是驻留对抗：8 个租户、4 低频 + 4 高频、每租户 1 会话，每批 8 条轨迹。配合 `MEMT_MAX_GPU_PUBLISHED_SLOTS=4` 让 8 个会话只有 4 个能驻留 GPU（host 需 ≥ 5，默认 21 足够），驻留权才成为必须争夺的资源。谁驻留由策略决定，不由 profile 决定。
- 频率是**时间**属性，不是会话数：`--tenant-intervals "quiet-00=250,heavy-00=1200"` 给单个租户指定到达间隔，组标签保留给报告；`plan.jsonl` 每个会话记录 `interval_ms`，报告输出 `frequency_rate_ratio_{min,median}`（实测 QPS ÷ 计划 QPS）。
- `--timeline` 把批次换成**到达过程**：每租户按 `--sessions-per-day "quiet=16,heavy=32"` 在一个虚拟日里均匀排会话，租户内一次只跑一个（下一个排在它结束之后），会话内轮次按 `--turn-interval-ms`（默认 3000）串行。虚拟时钟除以 `--speedup`（默认 50），24h 的投放量约 30 分钟回放完；并发由重叠的会话寿命自然涌现，没有波屏障。预期并发 ≈ 总日会话数 × 会话时长 × speedup ÷ 86400，GPU 槽位少于它才有驻留争夺。`plan.jsonl` 每个会话记录 `arrival_ms`，`plan.json` 记录每租户规划会话数与窗口；报告额外输出 `timeline_sessions_{planned,started,completed}`、`timeline_sessions_active_{mean,p50,p95,max}`、`timeline_session_{arrivals,completions}_per_min`、`timeline_session_duration_p95_ms`、`timeline_arrival_lag_p95_ms` 与 `timeline_tenant_session_ratio_{min,median}`（实测会话率 ÷ 规划会话率）。
- `multi40` 需要服务端容量跟上：`MEMT_MAX_SESSIONS=40`，且 GPU published 槽 + host 槽 ≥ 41（启动校验 `required = 40 − 21 + 1 = 20`，即 21 GPU + 20 host）；`MAX_RUNNING` 要在 24–32，否则 40 个会话里大多数排在 SGLang 的批上限之外，测到的是批上限而不是 MemT 的公平机制。
- 对照实验用相同轨迹、租户、批数和参数。`--only quiet-00` 保留该租户在原计划里的样本和时间表。`report.py --isolated` 把共享运行与该租户的独享运行按 (wave, source, turn) 配对，给出 `slowdown_p95` 与 `delta_ttft_*`；师兄报告的 φ 需要另建独享公平配额下的反事实恢复成本模型。
- 请求出现错误时会记录原因，跳过同会话依赖后续事件并以非零状态退出，先查看 `events.jsonl` 中的 `ok=false`。发布回执丢失时按 transaction 恢复确认，避免重复写入。

## 4. 对照组与压力实验

```bash
python ../pipeline.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile main --no-retain --out results/no-kv
python ../pipeline.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile main --tail-tokens 2048 --out results/early-commit
python ../pipeline.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile main --bursts 6 --burst-tokens 8192 --out results/burst
python ../pipeline.py quality --url "$URL" --trace "$TRACE_ROOT/nano5000" --out results/quality
python ../pipeline.py quality --url "$URL" --trace "$TRACE_ROOT/nano5000" --empty --out results/empty
```

- `--no-retain` 关闭会话 KV 保留，继续发送相同形式的完整上下文。默认保留 KV 时，下一轮严格续接服务端确认的输入和生成 token。生成上限 `--output-tokens 64`，温度 0，允许 EOS 提前停止。不同引擎的生成可能影响后续输入长度。写入材料固定为 WildChat 原始问答对。
- 默认低频、高频、延迟组分别每 3000、350、900 毫秒计划一次查询，可设置 `--quiet-ms`、`--heavy-ms`、`--deferred-ms`。低频与高频组每 3 轮提交一次，末尾补交，可设置 `--commit-every`。延迟组默认在末轮计划时间后 3000 毫秒提交，可设置 `--delay-ms`。`--tail-tokens` 在未提交的参考问答累计达到阈值时提前提交，按完整轮次检查，允许越过阈值。发布后清空客户端上下文。
- `--bursts 6` 给前六个高频会话安排相同目标时刻的长提交，在第二轮查询完成后执行。用各自前两轮的 token 重复或截断到指定长度，构造单次 prefill 压力。实际并发从事件的起止时间核对。普通多轮提交逐条发送完整 QA，在同一事务中一次发布。当前引擎为原子提交，连续分块、Shadow KV、集群迁移需要服务端扩展。
- 比较 LRU 与经济策略时，在服务端分别用下列设置重启，再对同一轨迹运行客户端。用不同的 `--out` 和 `--label` 标记配置。若启用成本账本，服务端直接使用内置的 `sglang.srt.ledger.accounting`，检查 `/memt/stats` 的 ledger 状态和失败计数。14 槽为压力实验起点，如出现准入失败，需一并报告。

```bash
export MEMT_SLOT_POLICY=lazy MEMT_MAX_GPU_PUBLISHED_SLOTS=14
export MEMT_MAX_HOST_STATE_BYTES=4294967296 MEMT_AUTO_EVICT=1
export MEMT_POLICY=lru  # 对照时改成 economic
bash scripts/start_nano.sh /models/MemT-1.0-Nano
```

记忆题按每套 80 道双事实召回、40 道变量覆写、40 道保留系统前缀问答生成，用真实 WildChat 对话作干扰，答案是合成的六位数序列。每题使用新会话，查询只携带问题和可选系统提示。按六位数顺序完全匹配评分。可用 `--limit 4` 先试跑。错误计入总题数。空记忆对照跳过写入。

## 5. 读结果

| 文件 | 用途 |
| --- | --- |
| run.json | 参数、数据版本、服务能力、完成标识、错误数、检查项或分题型准确率 |
| plan.jsonl / events.jsonl | 逐会话计划和逐操作实测。时间单位 ms，start_ms 相对本批起点，lag_ms 为实际启动减目标到达 |
| summary.csv | 全局、分组和逐租户汇总，运行结束自动生成，可用 python report.py results/shared 重算 |
| before.json / active-*.json / after.json | 实验前、首尾批关闭前与结束后的 stats、MemT 相关 Prometheus 指标和可选审计快照 |
| answers.jsonl | 每题类别、期望、预测数字、正确性及错误 |

TTFT 从发出 /generate 到首个含 token 的 SSE 帧，排除客户端等候和租约获取。ITL p99 只统计全程逐 token 返回的请求，合并帧请求数另列。所有流式间隔都计入 stream_gap_p99 和超过 200/400 ms 的卡顿数。commit_p95 含租约、begin、全部 prefill、publish 和释放。吞吐分母为每批首个计划起点到全部会话回放完成的墙钟时间之和，含计划空闲和队列等待，排除建连、建会话、快照和关闭。缓存比例为有 cached_tokens 返回的成功查询的缓存 token 总数除以其逻辑输入 token 总数，cache_coverage 记录覆盖查询数。迁移量按本次 session ID 从服务端统计汇总，指标缺失留空。建议固定硬件与参数，预热后每组重复 3–5 次。

公平按**干扰**读，不按饥饿读（`fair_guard` 已有 `max_deferrals` 上限，不存在无限排队）。`summary.csv` 的 `all` 行带一组 `interference_*` 字段，均由单次共享运行算出，不需要基线：

- `interference_direction_ratio`：高频组 TTFT p95 ÷ 低频组 p95。**大于 1 才说明高频承担了自己制造的代价**；小于 1 表示代价被转移给了低频。
- `interference_low_p95/p99/max_ms` 与 `interference_low_tail_ratio`（max÷p50）、`interference_worst_tenant_p95_ratio`（最差租户 p95 ÷ 各租户 p95 中位数）：低频组尾部，即「个别用户非常久」的程度。
- `interference_window_reply_rate` 以及按组拆开的 `interference_window_low_rate` / `_high_rate`：计划到达后 `--fair-window-ms`（默认 3000）内拿到首 token 的查询比例。窗口要大于该组单轮生成时长，否则测的是自身串行而不是干扰。
- `interference_low_wait_p95_ms` / `interference_high_wait_p95_ms`：计划到达至请求被接受的等待，含单会话自身串行。

需要「相对独享基线」的量用 `python python/report.py results/shared --isolated results/isolated`：逐查询配对(shared − isolated) 后给 `delta_ttft_p50/p95/p99/max`、`slowdown_p95` 与 `delta_over_2x_isolated_p95`（被推过自身独享 p95 两倍的查询数，公平时应为 0）。旧的 SLO 达成率 Jain 与 TTFT p95 的 CV/spread 已删除：前者在全员达标时恒为 1 且被样本量偏置，后者是绝对毫秒、跟随轨迹长度。

## 6. 可选重建数据

数据路径优先采用 `--data`，其次读取环境变量 `WILDCHAT_DIR`，最后使用第 1 节的服务器默认目录。可在其他机器上指定路径并生成到新目录。

```bash
python -m pip install -r requirements-prep.txt
python ../dataset/prepare.py --data /data/WildChat-1M --model /models/MemT-1.0-Nano --count 5000 --seed 1211 --out "$TRACE_ROOT/rebuilt"
```

只需本地 Parquet、Nano 的 tokenizer.json 与 chat_template.jinja。按 seed 打乱分片中行组和组内记录，从候选池按轮数、分词长度分层抽样。默认保留 3–10 轮，每轮上限 8192 token。首轮 turn_identifier 用于去重和配对，租户及到达时间由实验生成。500 和 5,000 两套均独立采样，可能重合。轨迹含可还原文本的 token ID，按原数据管理。更换分词器后需要重建。

混合语料由 `../dataset/mixed.py` 生成（`--count-per-dataset 5000` → `mixed_trace_15k`，共 15,000 条）：WildChat-1M 837,987 条会话、UltraChat-200k 515,311 条、Glaive-v2 112,960 条，各取 5,000 条。**这三源里只有 WildChat 带用户身份字段**（`hashed_ip`，原始数据里 178,724 个不同值），UltraChat 只有 `prompt_id`、Glaive 只有 `system`/`chat`；`prepare.py` 与 `mixed.py` 都刻意不读 IP/header，所以**轨迹里没有用户或会话字段，一条轨迹 = 一段多轮对话**。租户是 bench 侧按 profile 造的（`small` 5 个、`main` 24 个），到达时间与组别（低频/中频/高频/延迟提交）由 `plan` 决定；因此「一个数据集有多少用户」只能答原始数据的 178,724（WildChat）或无用户维度（另两源），「一个租户多少对话」等于 `waves × 每租户会话数`（`main` 低频租户 125 条、高频租户 375 条）。

语料来自 Zhao 等人的 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)，版本 `f12f35c1a0a6084770f68fa40a6167d36b1984e1`，采用 [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/)。随包轨迹是筛选、分词并加入合成评测题的衍生数据。分词器来自 [MemTensor/MemT-1.0-Nano](https://huggingface.co/MemTensor/MemT-1.0-Nano)，版本 `4c08f5aa0a07972ea9c5525fafdcd2af05a326d0`。
