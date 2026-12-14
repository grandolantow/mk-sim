"""Export the Track 1 v6.0 A5 resource certificates and source-backed summary."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import fields, is_dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from mk_sim import a5_resource_theory as a5
from mk_sim.physical_audit import _parse_10t_origin_graph
from mk_sim.theoretical_bounds import (
    load_and_prove_p15_116_captured_windows,
    load_p15_capture_evidence,
    prove_w13_adaptive_non_identifiability,
)


OUTPUT = a5.ROOT / 'outputs/mk-sim-v6-archive-20261211/track1_a5_theory_v6.json'
REPORT = a5.ROOT / 'dev_docs/megakernel-performance-model/2026-12-11-track1-a5-resource-theory-v6.md'
ROUTES = a5.ROOT / 'outputs/mk-sim-track1-20261210/p15-116-routing-capture'
OLD_ORIGIN = 'outputs/night-20261207-bs4/li-stock-graph/receipt/candidate/graphs/origin-device0-1316989-fcaeffd46f1846768564594bd8d9afcd.json'


def _decimal(value, places=6):
    value = Fraction(value)
    with localcontext() as ctx:
        ctx.prec = 40
        return f'{Decimal(value.numerator) / Decimal(value.denominator):.{places}f}'


def serialize(value):
    if isinstance(value, Fraction):
        return {'numerator': value.numerator, 'denominator': value.denominator, 'decimal': _decimal(value, 15)}
    if is_dataclass(value):
        return {f.name: serialize(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {key: serialize(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]
    return value


def _routing_transfer(proofs, weights, hardware):
    if proofs is None:
        return []
    raw = load_p15_capture_evidence(ROUTES)
    hbm = hardware['rates']['HBM']
    link = hardware['rates']['HCCS_TX']
    shard = weights['counts_by_category_bytes']['K17 local shard']
    expert = a5.build_moe_resource_ledger([1, 0, 0, 0, 0, 0, 0])
    per_expert = expert['w13_weight_bytes'] + expert['w2_weight_bytes']
    results = []
    for window in proofs['windows']:
        step = window['step']
        rank_rows = {int(rank): [tuple(b-a for a, b in zip([0, *group], group)) for group in layers]
                     for rank, layers in raw['by_step'][step]['per_rank_layer_groups'].items()}
        comm = a5.build_b8_resource_ledger(rank_rows, bandwidth=link)
        b = weights['common_bytes'] + shard + window['hottest_hbm_active_experts'] * per_expert
        seed = a5.build_kda_resource_ledger(cold_seed=True)['mandatory_seed_hbm_bytes']
        c8 = a5.build_c8_resource_ledger(distinct_kv_rows=2048)
        extra = seed + c8['li_pool_logical_unique_bytes'] + c8['sfa_kv_unique_logical_bytes']
        results.append({'step': step, 'evidence_kind': 'COUNTERFACTUAL_ROUTING_TRANSFER', 'status': 'unpaired',
                        'capture_identity_verified_for_source_p4': window['capture_identity_verified'],
                        'observation_contract_verified_for_p9b': False, 'routing_conservation_verified': True,
                        'same_window_U': None, 'certified_instance_speedup': None, 'bound_violation': None,
                        'common_weight_contract': 'P9-B fixed backbone / K17 deployment, cold weight',
                        'cold_weight_bytes': b, 'cold_weight_lower_ns': a5.capacity_bound_ns(b, hbm, 'B', required=True, resource='HBM'),
                        'with_cold_seed_and_unique_kv_lower_ns': a5.capacity_bound_ns(b + extra, hbm, 'B', required=True, resource='HBM'),
                        'seed_kv_extra_conditions': ['distinct cold VA seed, LI pool and minimum unique SFA rows',
                                                     'main graph has no complete recurrent state writeback'],
                        'b8_fixed_abi': comm, 'receipt_path': window['receipt_path']})
    return results


def _export_resource_dependencies(inventory, demands, family_ledgers):
    templates = a5.build_p9b_resource_dependency_templates()
    counts = Counter()
    kinds = {family: set() for family in templates}
    for row, op_demands in zip(inventory['operations'], demands, strict=True):
        family, template = row['family'], a5.dependency_template_for_operation(row)
        if not templates[family][template]['edges'] or not op_demands:
            raise ValueError(f'Incomplete physical resource mapping for op {row["op_id"]}')
        row['dependency_template'] = template
        counts[family, template] += 1
        kinds[family].update(d.demand_kind for d in op_demands)
    kinds['TP AllReduce'].update(('NETWORK_TX', 'NETWORK_RX', 'LOGICAL_GM_READ', 'LOGICAL_GM_WRITE',
                                 'VECTOR_LOGICAL_REDUCTION_BYTES'))
    return {
        family: {'operation_count': sum(counts[family, name] for name in graphs),
                 'resource_demand_kinds': sorted(kinds[family]),
                 'external_protocol_demands': family_ledgers[family].get('external_protocol_example'),
                 'templates': {name: {**graph, 'p9b_operations': counts[family, name]} for name, graph in graphs.items()}}
        for family, graphs in templates.items()
    }


def build_export(*, profile_scale=1):
    hardware = a5.validate_hardware_capacity_contract(a5.load_a5_capacity_evidence())
    inventory = a5.extract_p9b_graph_inventory(a5.load_p9b_capture())
    old_main, _, _, old_extra, _ = _parse_10t_origin_graph(OLD_ORIGIN)
    weights = a5.build_p9b_weight_inventory(inventory, old_main | old_extra)
    weights['legacy_origin'] = OLD_ORIGIN
    weights['legacy_origin_sha256'] = a5.file_sha256(a5.ROOT / OLD_ORIGIN)
    demands = a5.build_p9b_operation_demands(inventory, weights)
    proof = a5.prove_nested_full_graph_bounds(inventory, weights, hardware['rates'], operation_demands=demands)
    diag = a5.extract_p9b_rank_timings(verify_applied_queues=True)
    contract = proof['contract']
    if (diag['critical']['plan_sha256'] != contract.plan_digest
            or set(diag['applied_queue_proofs']) != set(contract.active_dp_ranks)
            or diag['workload']['window_rows'] != contract.window_rows
            or diag['workload']['prefix_tokens'] != contract.prefix_tokens):
        raise ValueError('P9-B proof and diagnostic observation have different physical identities')
    obs = {**diag['critical'], 'contract': contract}
    partition = proof['tiers']['A_partition']
    b_delta = weights['common_bytes'] - weights['legacy_common_bytes']
    delta = a5.capacity_bound_ns(b_delta, hardware['rates']['HBM'], 'B', required=True, resource='HBM')
    bridge = replace(partition, lower_ns=partition.lower_ns - delta, rule_id='P9B_legacy_BS4_weight_bridge',
                     evidence_refs=(OLD_ORIGIN, *partition.evidence_refs),
                     assumptions=(*partition.assumptions, 'legacy BS4 bridge is an accounting cross-check'))
    comparisons = {tier: a5.compare_contract_compatible_observation(item, contract, obs)
                   for tier, item in proof['tiers'].items()}
    weights['comparison'] = {'delta_bytes': b_delta, 'delta_ns': delta, 'legacy_certificate': bridge,
                             'legacy_ratio': a5.compare_contract_compatible_observation(bridge, contract, obs),
                             'self_parsed_ratio': comparisons['A_partition']}
    # Profiling is published as its own endpoint and statistic.
    profile = a5.load_p9b_profile_observations(duration_scale=profile_scale)
    p15 = load_and_prove_p15_116_captured_windows(ROUTES, v2_capacities=hardware['rates'])
    if p15 is None or p15['windows_proven_count'] != 4:
        raise ValueError('Expected four paired factors-only P4 windows')
    parts = Counter()
    for op in demands:
        for d in op:
            parts[d.family, d.resource, d.demand_kind, d.unit] += d.quantity
    dense = next(row for row in inventory['operations'] if row['op'] == 'glm53_10t_k13_shared_panelnz_w8')
    dense_weight = sum(x['bytes'] for x in weights['per_input_allocations'] if x['op_id'] == dense['op_id'])
    m, k = dense['inputs'][0][0]
    _, n = dense['outputs'][0][0]
    family = {
        'MoE W13/W2': a5.build_moe_resource_ledger([1] * 7),
        'KDA': a5.build_kda_resource_ledger(), 'C8 Attention': a5.build_c8_resource_ledger(),
        'Dense/Shared GEMM': {**a5.build_dense_shared_resource_ledger(m, n, k, weight_bytes=dense_weight, dtype='FP8'),
                             'source': weights['origin'], 'op_id': dense['op_id']},
        'Split-K Router': a5.build_router_resource_ledger(), 'mHC': a5.build_mhc_resource_ledger(),
        'LMHead': a5.build_lmhead_resource_ledger(),
        'B8 SHMEM': a5.build_b8_resource_ledger(bandwidth=hardware['rates']['HCCS_TX']),
        'TP AllReduce': {'p9b_calls': 0, 'reason': 'TP1', 'external_protocol_example': a5.build_tp_allreduce_resource_ledger(
            8 * 6144 * 2, 8, protocol='direct_peer_rsag')},
        'Embedding boundary': weights['embedding'],
        'Final norm boundary': {'weight_bytes': 6144 * 2, 'geometry': [8, 6144],
                                'source': weights['origin']},
    }
    resource_graphs = _export_resource_dependencies(inventory, demands, family)
    return {'schema_version': 'track1_a5_resource_theory_v6.0', 'hardware': hardware,
            'inventory': inventory, 'weight_inventory': weights, 'theory': proof,
            'operator_family_ledgers': family, 'per_operation_rank0_demands': demands,
            'family_resource_dependency_graphs': resource_graphs,
            'family_resource_extent_totals': [{'family': f, 'resource': r, 'demand_kind': k, 'unit': u, 'quantity': n}
                                              for (f, r, k, u), n in sorted(parts.items())],
            'family_resource_extent_scope': 'static site inventory before alias dedup; per-key/row coefficients and per-core SRAM allocations are site sums, not chip totals',
            'observations': {'diagnostic': diag, 'profile': profile, 'measure': a5.load_p9b_measure_receipt(),
                             'conditional_graph_comparisons': comparisons},
            'p15_p4_verified_windows': p15, 'p15_to_p9b_counterfactual': _routing_transfer(p15, weights, hardware),
            'w13_non_identifiability': prove_w13_adaptive_non_identifiability(inspect_wave7_trace=False),
            'ub_w13_k1_liveness': a5.validate_sram_liveness([a5.SRAMBuffer('W13 K1 UB live allocation', 204288, 0, 1)],
                                                          hardware['sram_bytes']['UB']),
            'proof_scope': ['All numeric floors use integers and Fraction until render.',
                            'HBM peak and all Cube/HCCS rates carry capacity assumptions.',
                            'Old BS4 comparison common ledger has explicitly defined tensor roles. Supplementary indexer storage is separately inventoried.',
                            'Full graph closure uses maxima unless causal barriers establish non-overlap.',
                            'No P9-B paired per-window routing capture is available in this export.']}


def render_report(result):
    inv, p = result['inventory'], result['theory']
    w = result['weight_inventory']
    diag, profile = (result['observations'][k] for k in ('diagnostic', 'profile'))
    bridge = w['comparison']
    k17 = p['k17']['certificate']
    lines = [
        '# A5 MegaKernel v6.0 资源与依赖证明', '',
        f'P9-B 在 npu-116 的诊断设备窗中，32 个窗口逐窗取八卡最慢值的中位数为 **{_decimal(diag["critical"]["ms"])} ms**。'
        f'固定主干 DP/EP 放置、BF16 词表 DP8 分片和单窗冷权重，P9-B 自解析权重界为 **{_decimal(p["tiers"]["A_partition"].lower_ns / 10**6)} ms**，'
        f'相对该实测的条件加速封顶为 **≤{_decimal(bridge["self_parsed_ratio"]["speedup_ceiling"], 2)}×**。', '',
        '## 端点与物理图', '',
        f'每卡 origin 有 {inv["op_count"]:,} 个算子、{inv["tile_count"]:,} 个物理 tile 和 {inv["node_count"]:,} 个 DAG 节点。'
        f'八卡各 {inv["mix_count"]:,} 个 MIX tile、{inv["queue_occurrences"]:,} 次队列出现，MIX 核配对错误为 0。'
        '诊断归档的八份 prepare 队列均与应用的离线计划逐项相同。', '',
        '| 设备端点 | 统计量 | ms |', '| --- | --- | ---: |',
        f'| `graph_device` | 256 条 rank-window 混合 P50 | {_decimal(diag["pooled"]["ms"])} |',
        f'| `graph_device` | 32 个窗口的最大 rank duration 再取 P50 | {_decimal(diag["critical"]["ms"])} |',
        f'| `pk_static_main_0` | 独立 profile，128 个目标事件混合 P50 | {_decimal(profile["persistent_kernel"]["ms"])} |', '',
        '逐窗最慢 rank 用 duration 聚合。共同时钟上的八卡首末包络需要另外对齐开始和结束时间。'
        '正式诊断为 `glm53-10t-dummy`，TP1/DP8/EP8，W8，前缀命中 8,960 token。', '',
        '## 资源容量与证明层级', '',
        '八卡 DeviceInfo 一致记录 32 AIC、64 AIV、1650 MHz。UB 物理容量按 256 KiB。W13 K1 同时驻留 204,288 B，在 192 KiB 软件预算下超出 7,680 B。L1/L0A/L0B/L0C 分别按 512/64/64/256 KiB。 '
        '[CANN 950PR/950DT 存储容量表](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TASSIGN.md)', '',
        '| 资源 | 证明输入 | 证据范围 |', '| --- | --- | --- |',
        '| HBM | 4.0 TB/s SI | SKU 标称峰值，冷读契约是条件 |',
        '| Cube FP4/FP8/BF16/FP32 | 1949.696 / 974.848 / 487.424 / 243.712 TFLOP/s | 声明峰值。llm-sim 分别为 1948 / 974 / 487 / 243.5 |',
        '| K16 HF32 | 487.424 TFLOP/s 上界情景 | FP32 权重，按高于 FP32 的保守峰速换算 |',
        '| HCCS | 350 GB/s 单向，400 GB/s 敏感性 | 拓扑条件。50 GB/s 与 1 µs 配置值只归档 |',
        '| L2 | 128 MiB | 容量条件。MTE、FixPipe、Scalar 及内部带宽缺通用服务上界 |', '',
        '| 层级 | 下界 ms |', '| --- | ---: |',
    ]
    lines.extend(f'| `{tier}` | {_decimal(c.lower_ns / 10**6)} |' for tier, c in p['tiers'].items())
    lines.extend(['', '语义层采用八卡总工作量守恒。独立主干每卡冷读一份公共权重，75 层每层至少激活 16 个专家，完整 BF16 词表在系统内至少读一份。'
                  '将总量除以八卡 HBM 峰值后，语义层、固定分区层和固定 ABI 层均为 7.423766 ms。', '',
                  '## 权重逐项核对', '', '| 权重类别 | BS4 桥接 B | P9-B B | 差 B |', '| --- | ---: | ---: | ---: |'])
    lines.extend(f'| {r["category"]} | {r["legacy_bs4_bytes"]:,} | {r["p9b_bytes"]:,} | {r["delta_bytes"]:+,} |'
                 for r in w['diff'])
    lines.extend(['', f'公共权重由 {w["legacy_common_bytes"]:,} B 增至 {w["common_bytes"]:,} B，差 **{bridge["delta_bytes"]:,} B** '
                  f'对应 **{_decimal(bridge["delta_ns"] / 1000, 3)} µs**。旧桥接界 **{_decimal(bridge["legacy_certificate"].lower_ns / 10**6)} ms** '
                  f'与新界的条件封顶均为 **≤{_decimal(bridge["legacy_ratio"]["speedup_ceiling"], 2)}×**。', '',
                  f'mHC 的 Hin/Mix 两节点共享同一 alpha 与 bias 对象，按来源分配 ID 去重。origin 未导出物理地址。'
                  f'C8 Indexer 的 APE/gamma/beta 额外可辨认 **{w["supplementary_c8_static_bytes"]:,} B**，单列于可对账的公共权重口径外。'
                  'Embedding 至少读一条 12,288 B 行，8 条查询发出 98,304 B 逻辑读取，实际唯一行数取决于 token。', '',
                  '## 九大算子族与边界', '',
                  '| 算子族 | 已证工作或依赖 |', '| --- | --- |',
                  '| W13/W2 | MXFP4 权重随活跃专家变化。Wave 7 Adaptive 为 4 strips，P9-B K1 为 M64 / 8 strips，内部 strip 数单列 |',
                  '| KDA | 主图 S0 产出 46,399,488 B 递推因子；完整状态 replay 写回在主图外。冷 seed 的 247,463,936 B 另有驻留条件 |',
                  '| C8 Attention | LI score 16 MIX，K14 Split4 32 MIX；每层 partial 4,210,688 B，读写按逻辑 GM 登记 |',
                  '| Dense / Shared GEMM | 从 origin 权重、scale、输入 shape 重算字节与 FLOP。共享 HBM 约束按全窗工作量处理 |',
                  '| Split-K Router | 16 shard，FP32 `[16,8,64]`，归并前写 32,768 B partial |',
                  '| mHC | 156 个 K16 projection，4,992 MIX。partial 25,600 B/处，后续归并分别消费 |',
                  f'| LMHead | Hidden AllGather → 55 个 BF16 分片 GEMM → Logits AllToAll。固定 ABI 界 **{_decimal(k17.lower_ns/1000,4)} µs** @350 GB/s，'
                  f'400 GB/s 时为 **{_decimal(p["k17_link_400"]["certificate"].lower_ns/1000,4)} µs** |',
                  '| B8 | 固定 Dispatch 单向 14,011,200 B/卡。远端 Return 用 `max(0, expert_rows - 8)`，仅进入固定 ABI |',
                  '| TP AllReduce | P9-B 为 TP1。外部 TP8 模板按 SHMEM 直连 ReduceScatter/AllGather 及张量负载单独建账 |',
                  '| 边界 | `gather_v2` Embedding 和最终 RMSNorm 单独映射 |', '',
                  '依赖窗口只有在静态权重等待后加载且绕过 L2 的 ABI 证据成立时，才计入全额权重 HBM。'
                  '具备容量证明时只计强制溢出。K17 逐卡使用 SHMEM TX 完成与 `shmem_quiet()` 的本地因果顺序，适用于跨卡到达偏斜。两段同步内的未知等待保留为结构。', '',
                  '## 资源依赖图', '',
                  '| 算子族 | P9-B 算子 | 依赖模板数 | 阶段资源 | 依赖类别 |', '| --- | ---: | ---: | --- | --- |'])
    for name, summary in result['family_resource_dependency_graphs'].items():
        templates = summary['templates']
        resources = sorted({r for graph in templates.values() for r in graph['resources_by_event'].values()})
        edge_kinds = sorted({e.edge_kind for graph in templates.values() for e in graph['edges']})
        lines.append(f'| {name} | {summary["operation_count"]} | {len(templates)} | {", ".join(resources)} | {", ".join(edge_kinds)} |')
    lines.extend(['', 'LI Score 按有效 pool key 登记每个 W8 面板 65,536 FLOP、132 B 逻辑 key/scale 读取及 MIX 交接。'
                  'K14 按有效 query-key 对分别登记 QK 和 PV 各 65,536 FLOP、528 B KV 逻辑搬运。Split 写 partial 后依赖 GM counter 解锁 Vector combine。', '',
                  'K16 发布 `CubeReady` 后，AIC 搬入权重和 AIV 准备 activation 并行推进。权重驻留 L1 且 AIV 发出 `VecReady` 后，Cube 才进入 GEMM。', '',
                  '图中的内部速率与事件开销保持符号形式。每条边限定到 tile 或通信阶段，SRAM 条目给出局部同时驻留量。'
                  'TP AllReduce 的直连模板为外部 TP 场景提供，P9-B 以 TP1 运行。', '',
                  '## P4 四窗 factors-only v2 证书', '',
                  '| Step | 下界 ms | 加速上限 |', '| ---: | ---: | ---: |'])
    for row in result['p15_p4_verified_windows']['windows']:
        v2 = row['v2_proof']
        exact = Fraction(**v2['L_inst_ms_fraction'])
        lines.append(f'| {row["step"]} | {_decimal(exact)} | ≤{_decimal(v2["certified_instance_speedup"], 2)}× |')
    lines.extend(['', 'P4 effective-env 启用 S0 factors。实例证书声明冷权重、冷 KDA seed、冷 LI pool 与冷 SFA 最少唯一 KV 行。'
                  'KDA 只计 1R seed。旧 1R1W 数值保存在 `historical_1R1W_archive`，证书状态为 `historical_superseded_1r1w`，加速封顶字段为空。'
                  '公共权重沿用 BS4 桥接账覆盖的张量范围。', '',
                  '## P4 路由迁移到 P9-B', '',
                  '| P4 Step | P9-B 迁移冷权重界 ms | B8 最大远端返回行 | 固定 B8 ABI TX 界 ms | 配对 |',
                  '| ---: | ---: | ---: | ---: | --- |'])
    for row in result['p15_to_p9b_counterfactual']:
        b = row['b8_fixed_abi']
        lines.append(f'| {row["step"]} | {_decimal(row["cold_weight_lower_ns"] / 10**6)} | '
                     f'{max(b["remote_return_rows_by_rank"].values()):,} | {_decimal(b["bound_ns"] / 10**6)} | `unpaired` |')
    lines.extend(['', '32 份归档路由 dump 与 P4 原始计时按 rank、request、position 对齐。迁移只用于反事实资源账本。'
                  'P9-B 自身同窗路由仍缺采集，因此四窗均留空真实 P9-B 上界与实例加速封顶。', '',
                  '机器证书包含原始来源、SHA256、精确分数、逐算子资源行和验证状态。', ''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--report', type=Path, default=REPORT)
    args = parser.parse_args()
    payload = build_export()
    for path, content in ((args.output, json.dumps(serialize(payload), ensure_ascii=False, allow_nan=False, indent=2) + '\n'),
                          (args.report, render_report(payload))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8', newline='\n')
        print(path)


if __name__ == '__main__':
    main()
