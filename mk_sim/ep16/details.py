"""Calibration, assumptions and certification details."""


def details(m):
    c = m["calibration"]
    o = c["observations"]
    ranks = [r["body_us"] for r in o["ranks"]]
    extra = c["incremental_us"]
    full = m["plans"]["full"]
    low,high = next(x["clean_itl_ms"] for x in m["counterfactuals"] if x["scenario"].startswith("C ·"))
    services = "、".join(f"{c[k][0]:.4f}/{c[k][1]:.4f}" for k in
                       ("stock_router_us","router16_us","router32_us"))
    lines = [f"""full 叠加图外同步仍需继续优化。场景 C 的条件预算为 **{low:.3f}–{high:.3f} ms**。
输入 `{m['physical_dir']}`，{m['op_count']} ops，{m['node_count']} nodes，{m['queue_tiles']} 队列项。
本次 stock 主图预测 {m['stock_us']/1000:.4f} ms，路由分片数 {m['shards']}（0 表示原始路由），内部 Combine 为 {m['fast_tiles']} tiles。

## 校准与误差

- clean 来自基准目录 summary.json 中 rep2 的 itl_enter_steady_2_plus_ms（{o['clean']['count']} 个样本）。
  从两节点 16 份 kernel_details.csv 筛选超过 10 ms 的 pk_static_main_0，排除同名短任务，31 次长调用取零基 [2,28)，下一次开始划定周期。
  416 个周期均值 {o['period_us']/1000:.5f} ms，主图 {o['body_us']/1000:.5f} ms，间隙内核区间并集 {o['busy_us']/1000:.5f} ms，空闲 {o['idle_us']/1000:.5f} ms。clean 和 profiler 分开计时。
- EP8 参考 ITL 28.94 ms，主图取对照笔记的 25.102 ms。Wave 3.2 P9-B L0 为 {c['ep8_raw_us']/1000:.6f} ms，乘 {c['scale']:.9f} 对齐 EP8。
  EP16 以 native DAG、BEFORE counter、复用依赖和 lane FIFO 计算最长路径，保留 MIX 三重所有权和物理等待 lane 去重。继承逐 worker 服务时间，不重算 L1 总线竞争。
  零额外链路开销时为 {c['zero_extra_us']/1000:.6f} ms，余量 {(c['predicted_us']-c['zero_extra_us'])/1000:.6f} ms 用一个参数拟合。相对 EP8 总增量 {c['delta_ep8_us']/1000:.6f} ms。
- rank 0–7 在 npu-124，8–15 在 npu-118。每 rank 8 个 token，全局 128 个，top-16 共 2048 次分派。均衡时每 rank 接收 128 次，7 个本地专家。EP8 到 EP16 全局翻倍，单 rank 均值保持。未采到逐 token 路由偏斜。
  HCCS/MTE 服务沿用 EP8。每槽 16 个 Send，17 个 Receive 含一份元数据，首尾各 16 个 Combine，其他 73 槽按实采数。每 peer 包预算 27136 B 加 64 B，slot 435200 B，stage 68291584 B。
  16 路独立时钟在 Send 后同步，同一 worker 的互逆 Combine 等待双方较晚完成。跨节点 RoCE/RDMA 等效额外时间为 {c['extra_us']:.6f} µs，按 22/18/60% 分给远端 Send、Receive、Combine，分别为 {extra['send']:.5f}、{extra['receive']:.5f}、{extra['combine']:.5f} µs（缩放前）。同阶段多 tile 并行。
  比例是先验。总时长只能辨识一个残差，不能把它全部归因于 RDMA。
- 全样本均值拟合残差 {c['residual_us']:.6f} µs。前 13 窗的 rank 中心化偏移仅校正最终时钟，后 13 窗中心化 RMSE 为 {c['last13_centered_rmse_us']:.3f} µs。
  两半均值分别 {c['first13_us']:.2f}、{c['last13_us']:.2f} µs，存在时间漂移。16 rank 实测均值范围 {min(ranks):.2f}–{max(ranks):.2f} µs，实测/模型标准差 {c['measured_rank_std_us']:.3f}/{c['predicted_rank_std_us']:.3f} µs，逐 rank RMSE {c['rank_rmse_us']:.3f} µs。整体拟合无独立泛化验证。
- [op_map.json](op_map.json) 按名称及出现次序映射 EP8 P9-B，由 overlay 修正 E112、路由工作区和 B8 形状。stock BF16 矩阵服务按 prolog + 12 个 K512 估计，TopK 沿用 reduce 锚点。stock、16、32 的两段服务时间分别为 {services} µs。E112 临时张量为 [shards,8,128]。K2 的 K 工作量按 16/shards 缩放，并为额外 FP32 partial 计读取成本。

## 搜索与审计

固定 owner，对关键路径、B8 通信紧迫度及混合优先级施加 Wave7 约束。C8 在 prep 周边切图，尝试单 lane 插入后回投整图。
118 ABCCBA 中 60 位置改动省 99.10 µs，752 位置只省 41.94 µs。因此 QB 的 local tile 31 减 4.5 µs，并测试不修正与减 6 µs。禁止导出宽范围 BONLY8 交换，保守版也排除 solo QB 试探。下表显示在优选种子上反转 prep/IdxProj、交换 K16 与相邻 AIV 等试探，负值表示变慢。种子已有的收益不能重复计入。

| 试探 | 相同队列或相对种子增益 | 变化位置 |
|---|---:|---:|"""]
    for x in m["search"]:
        note = x.get("same_as") or x.get("reject") or (f"{x['gain_us']:+.3f} µs" if "gain_us" in x else "种子")
        lines.append(f"| {x['label']} | {note} | {x.get('edits','—')} |")
    lines.append(f"""
扰动以两个节点代表时钟的较慢者筛选，基线与候选同扰动。链路 ±20%、分派占比 20/60%、短算子与门控 ±20% 及 QB 三档逐项见 MANIFEST。最终数字用 16 rank 联合回放。

各 rank 核验 PID、原始 SHA、执行任务、槽位、epoch、workspace 和传输绑定。去掉 PID/revision 后 native 图逐字节一致，op、队列、审计也一致。
用 optimize_w8_plan.py 的 EP16 Problem.validate、wave7_lane_priority 和 direct_stage_checks，
执行 glm53_w8_transport.py 的 fused 审计分支，复用本地 outputs/dspark/124-20261206/ep8_w8/ep8_w8.py 的同步图与执行检查。
按候选 BEFORE counters + FIFO 复验 {full['physical_checks']} 组路径。{full['communication_groups']} 个通信实例在相同 rank 图上合并，跨 rank 环必投影为环。
对照 acceptance/static_owner_queue_10t.h 的 V1 ASCII、FNV、分隔符、固定归属和 DAG，及 glm53_mk_ep.py 的 SHA 门禁。未运行编译后的 BlockRT loader 或重建候选 AFTER counters。
""")
    return "\n".join(lines)


ROADMAP = """
## 验证顺序与限制

1. 16 个 rank 设置 `DS7_W8_ALLOW_OWNER_QUEUE=1`，`MK_GLM53_10T_OWNER_QUEUE` 指向同一计划，`MK_GLM53_10T_OWNER_QUEUE_SHA256` 使用对应小写摘要。先做 stock/full/conservative 的对称交错实测，核对计划摘要、零 fallback、token 与非有限值，再看 clean ITL。两候选差距小，模拟排序不足以替代实测。
2. K2、Combine 改数目前只修改服务包络，保留输入图的 lane 和 counter。快 Combine 假设本地服务一半固定、一半按 32/tiles 缩放，远端增量按实采 tiles/目标 tiles 缩放。首尾不变。实际拥塞、64 lane 占用可能抵消收益。优先重采 K2-16 与 Combine64，分别复跑优化，再验证 A。
3. 计数器把每个唤醒权重 W 限为 min(W,8)，保留固定唤醒和全部依赖。FB/GB 把 59 对投影的两段服务合计缩放到单段的 1/1.5/2 倍，仍保留两次调度。Send early 假设隐藏一半跨节点 Send 增量，Send+Receive 同时隐藏则各减半，不越过 epoch。B/C 依赖运行时或内核改动。D 展示保留 32 tiles 时的余量。
4. 同一 w8-physical 契约可用 `python -B simulator/mk-sim/run_ep16_sim.py optimize --physical-dir <目录> --out-dir outputs/mk-sim-ep16-20261212/<新目录>`。变图必须重生成，禁止复用旧计划。新图沿用原始拟合，未知算子、非对称图或未通过审计会拒绝导出。ITL 预算假设图内改善一比一迁移且不与图外重叠，新 capture 需另测 clean。详见 [MANIFEST.json](MANIFEST.json)。
"""
