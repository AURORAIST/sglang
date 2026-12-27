# 真实多轮语料的多租户回放

工作目录为 /home/lxy/infra/1211/memt-sglang/memledger_lab。使用项目虚拟环境。下面的 run 需要已经就绪的 MemT 服务，不能直接指向普通推理端点。

```bash
ROOT=/home/lxy/infra/1211
PY="$ROOT/.venvs/memtsglang/bin/python"
TRACE="$ROOT/dataset/mixed_trace_15k"
EXP="$ROOT/experiment-runs/timeline-real-1798250255054230950"
"$PY" pipeline.py run --trace "$TRACE" --plan "$EXP/return" --url "http://127.0.0.1:${MEMT_PORT:-30000}" --out "$EXP/run-$(date +%s)" --label revisit
```

## 已冻结计划

day、poisson、gamma、burst、skew、return 使用同一批 896 条不同的对话，3584 次查询、1416 次 Commit。默认 40 租户中 24 个每天 16 次、16 个每天 32 次。tiers 为 24 租户三档，每档 8 个租户，576 个会话，2325 次查询，912 次提交。偏斜组重新分配对话归属，前 8 个租户合计 717 次。租户身份和到达时间是实验设定。真实语料提供问题和历史，回答由服务端生成，记忆提交使用语料中的参考历史。

- day 使用带初相和小幅抖动的均匀到达。poisson 使用固定会话总量条件下的到达时刻。gamma 使用形状 0.25 的归一化 Gamma 间隔。burst 把每小时的到达压到前 10 分钟。
- return 有 400 个会话在首次非末轮提交后复访。客户端释放租约，保持原会话打开，至少等待 30 秒墙钟，重新获取租约并检查版本。一次复访并不意味着一次真实换入。租户锁与可选的 max-lanes 上限作用于整个会话，含离开期。默认不限制全局通道。
- 压缩因子 50 作用于会话到达。轮间 3000 ms 和复访间隔按回放墙钟计。到达窗口 1728 秒，实际包括排队和排空。最早可执行时刻 eligible_ms 单独记录。
- 重新生成时通过 pipeline.py plan --timeline --profile multi40 设置 --arrival spread|gamma|poisson|burst，另可用 --skew80 或 --revisit-ms 30000。单独评估时仅改变一项。批量脚本 bench/scripts/timeline_ab.sh 用 ARRIVAL、SKEW80、REVISIT_MS 配置，LRU 和 SpaceFair 共享同一计划与环境权重。仅在指定空闲 GPU 后启动。两组对照仅检验存储策略。

## 时间图

run 自动生成 plots/timeline.svg 和 plots/time.csv。重画可使用 python bench/python/plots.py run 结果目录。横轴为实验开始后的墙钟，点代表窗口起点。长实验按 60 秒，中等按 5 秒，短实验按 1 秒，末窗按实际时长。完成数与双达标吞吐按结束时间，时延按请求启动时间，达标率按原计划到达窗口统计，失败或未执行计为未达标。最差租户仅在该窗口有计划需求的租户中取最小值。无需求窗口留空。

图中的 TTFT 从客户端开始该操作计入租约和重试，TBT 使用客户端可见间隔。严格图表口径为 TTFT ≤120 ms 且单请求可见间隔 P95 ≤55 ms（可用 CLI 调整），合并帧无法确定逐词元间隔时不计成功。旧 summary 的尝试口径与此不同。分钟表的用户数指收到回答的去重租户数。Pareto 图单独保留原有坐标。

## 验证边界

9 项 bench 回归通过。http 是小规模协议测试，5 租户、10 会话、42 查询、14 提交、3 次复访，使用 1.2 秒间隔。服务端回复由测试替身生成。新时间线还须以真实模型验证驻留争用、恢复开销与性能。历史 H20 数据不可代替该验证。
