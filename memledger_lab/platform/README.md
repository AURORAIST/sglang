# MemT 平台：多租户/客户端层 + WildChat 多租户基准

本仓库只拥有 **客户端与多租户层** 和 **数据集基准**：

- `memt_core`：与推理引擎无关的协议常量、请求校验、会话事务状态和快照身份工具。
- `memt_client`：`memt-http-v1` 客户端（`NativeClient`、`MemTSession`、chat template/解析器）。
- `memt_platform.bench`：把 WildChat 轨迹切分到多租户/多会话计划并按计划并发回放的压测驱动，附带探针、质量评测和结果汇总。

**SGLang 是外部后端**，不在本仓库内。基准进程只通过 HTTP 访问 `memt-http-v1` 服务（`--url`，默认 `http://127.0.0.1:30000`），模型进程和压测进程可以使用各自的 Python 环境，也可以把 `--url` 指向远程可达的服务。本仓库没有任何 `import sglang` / `torch` / `transformers` 依赖，`tests/core` 里有一条用例专门守着这个边界。

## 仓库结构

```
platform/                   # 位于 memledger_lab/platform
├── pyproject.toml          # 打包与依赖（src layout）
├── README.md
├── scripts/
│   └── start_backend.sh    # 启动后端（sglang）的可选脚本
├── src/
│   ├── memt_core/          # 协议与快照身份（无重依赖）
│   ├── memt_client/        # memt-http-v1 客户端
│   └── memt_platform/
│       └── bench/          # 回放驱动：bench/client/workload/report/prepare/tenant
└── tests/
    ├── core/               # memt_core 单元测试
    ├── client/             # memt_client 单元测试
    └── bench/              # 离线集成测试（本地伪造 HTTP 服务）+ nano500 轨迹夹具
```

## 1. 安装与离线验证

需要 Python 3.10 或更新版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

准备轨迹（需要 `pyarrow`、`jinja2`、`tokenizers`，已在上面的依赖里）。默认读取 `/home/lxy/infra/1211/1211/WildChat-1M` 及其子目录中的 Parquet 文件，把 `MODEL` 换成 Nano 模型目录。先生成 500 条轨迹便可运行单元测试、probe 和 small；需要正式实验时再生成 5,000 条。

```bash
MODEL=/models/MemT-1.0-Nano
python -m memt_platform.bench.prepare --model "$MODEL" --count 500 --out traces/nano500
python -m memt_platform.bench.prepare --model "$MODEL" --count 5000 --out traces/nano5000
```

跑测试与只生成计划的 `plan`：

```bash
python -m pytest -q tests/core tests/client tests/bench
python -m memt_platform.bench.bench plan --trace traces/nano5000 --profile main --waves 1 --bursts 6 --out results/plan
```

测试使用本机临时 HTTP 服务，验证会话隔离、丢失发布回执、断流、合并帧、负对照、24 租户回放与配对统计。`plan` 只生成时间表，不连接后端。所有命令的 `--out` 指向新目录，重复试验请更换目录名。运行前检查轨迹 SHA-256。

## 2. 启动后端（可选）

已有服务时直接执行第 3 节。新起服务时，在 Linux CUDA 服务器的 **SGLang 环境** 中执行以下命令。这里的 SGLang 是后端服务，需包含 `sglang.srt.memory.runtime` 和 `sglang.srt.models.memt`。示例按 Nano BF16、TP2、单副本配置，模型目录应包含配套配置、分词器和全部权重。

```bash
python -c "import sglang.srt.memory.runtime as m; print(m.__file__)"
bash scripts/start_backend.sh /models/MemT-1.0-Nano
```

脚本默认监听 127.0.0.1:30000，可设置 `HOST_IP`、`MEMT_PORT`、`TP_SIZE`、`MEM_FRACTION` 或在模型路径后传入额外的 SGLang 参数。默认逻辑会话和并行事务上限各 40，预填充上限 24,576，KV token 预算 65,536。按实际显存、KV 与 Mamba 池容量调整。需要测槽位回收时，在服务端启动前和客户端运行前将 `MEMT_AUDIT_TOKEN` 设成相同值。服务启用 API 密钥时，客户端从 `SGLANG_API_KEY` 读取。

## 3. 验收后再压测

在客户端环境中执行。远程运行请把 URL 改为可达的服务地址。

```bash
URL=http://127.0.0.1:30000
python -m memt_platform.bench.bench probe --url "$URL" --trace traces/nano500 --out results/probe
python -m memt_platform.bench.bench run --url "$URL" --trace traces/nano500 --out results/small
python -m memt_platform.bench.bench run --url "$URL" --trace traces/nano5000 --profile main --out results/shared
python -m memt_platform.bench.bench run --url "$URL" --trace traces/nano5000 --profile main --only quiet-00 --out results/isolated
python -m memt_platform.bench.report results/shared --isolated results/isolated
```

- `probe` 使用两个不同的已写入会话和一个空会话，提相同的问题，验证发布、回滚后的版本与召回、跨租户串读、KV 驻留、发布后旧 KV 失效和覆写。设置审计令牌后，比较关闭前后可观测的池占用，建议独占服务执行。未配置审计令牌时明确记录跳过。
- `small` 为 4 租户、6 会话。`main` 每批使用 12 个低频单会话租户、8 个高频三会话租户、4 个延迟提交单会话租户（租户分组与配额见 `src/memt_platform/bench/tenant.py`）。每批重新创建会话，按计划并发回放，同一会话严格串行。每个租户在服务端按 `tenant_id` 归集，每个会话有独立记忆。默认一批。5,000 条全量使用 `--profile main --waves 125`。
- 对照实验用相同轨迹、租户、批数和参数。`--only quiet-00` 保留该租户在原计划里的样本和时间表。配对结果是共享运行减独享运行的 TTFT 差。
- 请求出现错误时会记录原因，跳过同会话依赖后续事件并以非零状态退出，先查看 `events.jsonl` 中的 `ok=false`。发布回执丢失时按 transaction 恢复确认，避免重复写入。

## 4. 对照组与压力实验

```bash
python -m memt_platform.bench.bench run --url "$URL" --trace traces/nano5000 --profile main --no-retain --out results/no-kv
python -m memt_platform.bench.bench run --url "$URL" --trace traces/nano5000 --profile main --tail-tokens 2048 --out results/early-commit
python -m memt_platform.bench.bench run --url "$URL" --trace traces/nano5000 --profile main --bursts 6 --burst-tokens 8192 --out results/burst
python -m memt_platform.bench.bench quality --url "$URL" --trace traces/nano5000 --out results/quality
python -m memt_platform.bench.bench quality --url "$URL" --trace traces/nano5000 --empty --out results/empty
```

- `--no-retain` 关闭会话 KV 保留，继续发送相同形式的完整上下文。默认保留 KV 时，下一轮严格续接服务端确认的输入和生成 token。生成上限 `--output-tokens 64`，温度 0，允许 EOS 提前停止。不同引擎的生成可能影响后续输入长度。写入材料固定为 WildChat 原始问答对。
- 默认低频、高频、延迟组分别每 3000、350、900 毫秒计划一次查询，可设置 `--quiet-ms`、`--heavy-ms`、`--deferred-ms`。低频与高频组每 3 轮提交一次，末尾补交，可设置 `--commit-every`。延迟组默认在末轮计划时间后 3000 毫秒提交，可设置 `--delay-ms`。`--tail-tokens` 在未提交的参考问答累计达到阈值时提前提交，按完整轮次检查，允许越过阈值。发布后清空客户端上下文。
- `--bursts 6` 给前六个高频会话安排相同目标时刻的长提交，在第二轮查询完成后执行。用各自前两轮的 token 重复或截断到指定长度，构造单次 prefill 压力。实际并发从事件的起止时间核对。普通多轮提交逐条发送完整 QA，在同一事务中一次发布。连续分块、Shadow KV、集群迁移需要服务端扩展。
- 比较 LRU 与经济策略时，在服务端分别用下列设置重启，再对同一轨迹运行客户端。用不同的 `--out` 和 `--label` 标记配置。14 槽为压力实验起点，如出现准入失败，需一并报告。

```bash
export MEMT_SLOT_POLICY=lazy MEMT_MAX_GPU_PUBLISHED_SLOTS=14
export MEMT_MAX_HOST_STATE_BYTES=4294967296 MEMT_AUTO_EVICT=1
export MEMT_POLICY=lru  # 对照时改成 economic
bash scripts/start_backend.sh /models/MemT-1.0-Nano
```

记忆题按每套 80 道双事实召回、40 道变量覆写、40 道保留系统前缀问答生成，用真实 WildChat 对话作干扰，答案是合成的六位数序列。每题使用新会话，查询只携带问题和可选系统提示。按六位数顺序完全匹配评分。可用 `--limit 4` 先试跑。错误计入总题数。空记忆对照跳过写入。

## 5. 读结果

| 文件 | 用途 |
| --- | --- |
| run.json | 参数、数据版本、服务能力、完成标识、错误数、检查项或分题型准确率 |
| plan.jsonl / events.jsonl | 逐会话计划和逐操作实测。时间单位 ms，start_ms 相对本批起点，lag_ms 为实际启动减目标到达 |
| summary.csv | 全局、分组和逐租户汇总，运行结束自动生成，可用 `python -m memt_platform.bench.report results/shared` 重算 |
| before.json / active-*.json / after.json | 实验前、首尾批关闭前与结束后的 stats、MemT 相关 Prometheus 指标和可选审计快照 |
| answers.jsonl | 每题类别、期望、预测数字、正确性及错误 |

TTFT 从发出 /generate 到首个含 token 的 SSE 帧，排除客户端等候和租约获取。ITL p99 只统计全程逐 token 返回的请求，合并帧请求数另列。所有流式间隔都计入 stream_gap_p99 和超过 200/400 ms 的卡顿数。commit_p95 含租约、begin、全部 prefill、publish 和释放。吞吐分母为每批首个计划起点到全部会话回放完成的墙钟时间之和，含计划空闲和队列等待，排除建连、建会话、快照和关闭。缓存比例为有 cached_tokens 返回的成功查询的缓存 token 总数除以其逻辑输入 token 总数，cache_coverage 记录覆盖查询数。迁移量按本次 session ID 从服务端统计汇总，指标缺失留空。建议固定硬件与参数，预热后每组重复 3–5 次。

## 6. 可选重建数据

数据路径优先采用 `--data`，其次读取环境变量 `WILDCHAT_DIR`，最后使用第 1 节的默认目录。可在其他机器上指定路径并生成到新目录。

```bash
python -m memt_platform.bench.prepare --data /data/WildChat-1M --model /models/MemT-1.0-Nano --count 5000 --seed 1211 --out traces/rebuilt
```

只需本地 Parquet、Nano 的 tokenizer.json 与 chat_template.jinja。按 seed 打乱分片中行组和组内记录，从候选池按轮数、分词长度分层抽样。默认保留 3–10 轮，每轮上限 8192 token。首轮 turn_identifier 用于去重和配对，租户及到达时间由实验生成。500 和 5,000 两套均独立采样，可能重合。轨迹含可还原文本的 token ID，按原数据管理。更换分词器后需要重建。

语料来自 Zhao 等人的 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)，版本 `f12f35c1a0a6084770f68fa40a6167d36b1984e1`，采用 [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/)。随包轨迹是筛选、分词并加入合成评测题的衍生数据。分词器来自 [MemTensor/MemT-1.0-Nano](https://huggingface.co/MemTensor/MemT-1.0-Nano)，版本 `4c08f5aa0a07972ea9c5525fafdcd2af05a326d0`。
