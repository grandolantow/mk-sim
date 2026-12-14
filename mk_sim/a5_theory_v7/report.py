"""Render the exact objects returned by build_certificate, without reloading v6."""
from fractions import Fraction

from .evidence import HARD, PATH, TERA, fmt


def render(cert, json_sha256):
    p, old = cert["p9b"], cert["previous"]
    w, t, comp = p["weights"], p["tiers"], p["compute"]
    k, n = p["k17"]["350"], p["network"]["350"]
    cut, isa, mem = k["prefix_cut"], cert["isa"], cert["sram"]
    skus, hw = cert["skus"], cert["hardware_references"]["llmsim_audit_only"]
    dt = skus["DT32"]
    inv, obs, compare = p["inventory"], p["observation"], p["conditional_comparison"]
    lines = []

    def paragraph(s):
        lines.extend((s, ""))

    def table(headers, rows):
        lines.extend(("| "+" | ".join(headers)+" |", "| "+" | ".join("---" for _ in headers)+" |"))
        for row in rows:
            lines.append("| "+" | ".join(str(c).replace("|", "&#124;") for c in row)+" |")
        lines.append("")

    def decimal(x, places=6):
        return fmt(x, places) if x is not None else "—"

    def peak(sku, mode):
        cap = sku["rates"].get(mode)
        return decimal(Fraction(cap.amount_si, TERA), 4) if cap and cap.amount_si else "—"

    paragraph("# Track 1 v7.0 · A5 MegaKernel 理论资源与依赖证书")
    paragraph(f"机器证书 `track1_a5_theory_v7.json`，SHA256 `{json_sha256}`。"
              "表格小数按显示精度舍入，证明和比较使用 JSON 中的有理数。")
    paragraph(f"**P9-B 在单窗冷权重、固定编码与放置条件下，全图下界为 "
              f"{fmt(t['A_ABI']['lower_ms'],9)} ms。** "
              f"同端点实测 {fmt(obs['ms'])} ms，条件加速封顶 {decimal(compare['speedup_ceiling'],2)}×，"
              f"比较状态 `{compare['status']}`。未验证每个窗口实际初始驻留，未签发 P9-B 路由实例加速证书。")
    paragraph("## 1. 复算范围与 v6 差异")
    paragraph(f"实际设备资料来自 {p['devices']['host']}，共 {len(p['devices']['devices'])} 份 DeviceInfo。"
              f"每份记录 AIC、AIV、两者 MHz 为 {p['devices']['devices'][0]['config']}。"
              "核频属于配置证据，DT 型号和最大时钟是条件。未按目录名推断另一台设备。")
    paragraph(f"每 rank 有 {inv['op_count']:,} 个算子、{inv['tile_count']:,} 个物理 tile、"
              f"{inv['node_count']:,} 个图节点，含 {inv['mix_count']:,} 个 MIX tile，"
              f"队列出现 {inv['queue_occurrences']:,} 次。MIX 的多 lane 出现只计一次矩阵工作。")
    paragraph(f"观测来自 {obs['trial']} 的 {p['window_count']} 窗，逐窗最大 rank duration 的中位数。"
              f"另有 pooled P50 {fmt(p['pooled_ms'])} ms 和独立 profile 的 pk_static_main_0 "
              f"{fmt(old['profile_ms'])} ms，均不用于上面的比值。")
    table(("项目", "v6", "v7"), [
        ("Cube BF16 TFLOP/s", fmt(old["bf16_T"],4), peak(dt,"CUBE_BF16")),
        ("Cube FP8 TFLOP/s", fmt(old["fp8_T"],4), peak(dt,"CUBE_FP8")),
        ("Cube FP4 → MXFP4 TFLOP/s", fmt(old["fp4_T"],4), peak(dt,"CUBE_MXFP4")),
        ("W13 可用 UB B",old["w13_usable_B"],mem["plans"]["W13_K1"]["usable_B"]),
        ("固定 Cube 可定价部分 μs",fmt(old["fixed_cube_us"]),fmt(comp["static"]["lower_ns"]/1000)),
        ("K17 Cube 波次 μs", fmt(old["k17_wave_us"]), fmt(k["cube_wave_us"])),
        ("固定协议 TX μs，v7 纳入远端返回", fmt(old["fixed_tx_us"]), fmt(n["abi_min_tx_us"])),
        ("ABI 冷读下界 ms", fmt(old["abi_ms"],9), fmt(t["A_ABI"]["lower_ms"],9))])
    paragraph(f"v6 同时记录软件 UB 预算 {old['software_budget_B']:,} B。v7 按单 AIV 用户预算统一校验。"
              "固定 Cube 部分的模式覆盖也有变化，v7 保留两种未获速率证明的 FP32 工作量。")
    idx = p["resource_index"]
    paragraph(f"p9b.resource_index 收录 rank 0 的 {sum(len(r['demands']) for r in idx['operations']):,} 条需求，"
              f"覆盖 {len(inv['family_counts'])} 个算子族。按 allocation 去重的固定权重与本地词表共 "
              f"{idx['static_union_B']:,} B。模板边约束单 tile 或 peer 阶段，不能直接串行相加。")
    paragraph("## 2. SKU、算术强度与工作负载")
    paragraph("白皮书表 3-1 将 Cube 与合计算力分列。A5 按 C × 16³ × 2 × f 推导 BF16，"
              "FP8 与 MXFP4 分别取两倍与四倍。TF32 使用半速情景，HF32 开启与严格 FP32 均保留符号。"
              "DT 的容量选项不与各核数强行绑定。A3 每行按单逻辑域展示，跨域必须重新分片。"
              "A2 为 910B2 核频推导，A3 和 800I 算力为配置情景。旧代原生 MX 路径不适用。")
    table(("SKU", "AIC/AIV", "域", "HBM 型号及 GB", "GB/s", "L2 MiB", "BF16 T", "FP8 T", "MXFP4 T", "TF32 T", "V16 T"), (
        (key, f"{s.aic or '—'}/{s.aiv or '—'}", s.logical_domains,
         s.memory_type+" "+"/".join(map(str,s.memory_gb_options)), s.hbm_gbs, s.l2_mib,
         *(peak(row, r) for r in ("CUBE_BF16","CUBE_FP8","CUBE_MXFP4","CUBE_TF32","VECTOR_FP16")))
        for key,row in skus.items() for s in (row["hardware"],)))
    paragraph("Ridge = P/B，单位 FLOP/B。仅权重临界 M = Ridge × 每权重字节 / 2。"
              "每 32 个 MX 权重计一个字节 scale。完整 GEMM 还需计入端点要求的输入输出。")
    table(("SKU", "BF16 Ridge", "FP8 Ridge", "MXFP4 Ridge", "V16 Ridge", "BF16 M", "MXFP8 M", "MXFP4 M"), (
        (key, *(decimal(row["ridge_flop_per_B"].get(r),4) for r in
                ("CUBE_BF16","CUBE_FP8","CUBE_MXFP4","VECTOR_FP16")),
         *(decimal(row["weight_only_critical_M"].get(m),4) for m in ("BF16","MXFP8","MXFP4")))
        for key,row in skus.items()))
    sample = cert["workloads"][0]
    paragraph(f"固定 BF16 GEMM，N={sample['n']}，K={sample['k']}，F=2MNK，"
              "Q=2KN+2M(K+N)，输入权重冷读且输出强制写回。下表为 max(F/P,Q/B)，单位 μs。"
              "这是分阶段工作量示例，不能解释为服务时延。")
    paragraph("表中 H 表示 HBM 主导，C 表示 Cube 主导。")
    table(("阶段","M","FLOP/B",*skus), ((row["workload"],row["m"],fmt(row["intensity"],3),
          *(fmt(row["times_us"][key],3)+" "+"/".join("H" if r == "HBM" else "C"
            for r in row["dominant"][key]) for key in skus)) for row in cert["workloads"]))
    paragraph("P9-B 相同权重账本按 HBM 迁移。跨 SKU 未配对实测，不计算加速比。")
    table(("型号","权重下界 ms"), ((key,fmt(v)) for key,v in p["migration_ms"].items()))
    paragraph(f"llm-sim 配置审计覆盖 {len(hw)} 份文件。"
              f"DT-8P 与 PR-32P 均填入 {hw['A5-POD-DT-8P.json']['cube_fp16']} 和 "
              f"{hw['A5-POD-PR-32P.json']['cube_fp16']} T，未用作 A5 Cube 上限。"
              "配置中的 dies、total_mem_size、P2P 和带宽比例不能代替物理域与定向链路证明。")
    paragraph("## 3. 内存、指令与通路")
    paragraph(f"UB 每 AIV 物理 {mem['physical_ub_B']:,} B、用户可用 {mem['A5_KiB']['UB']} KiB。"
              "按核分别校验对齐、地址重叠、最后消费者、BufferID 释放和复用。"
              f"SSBuffer 消息通路按架构资料建模，{mem['SSBuffer']['reported_KiB']} KiB 属 "
              f"{mem['SSBuffer']['grade']} 级记录，容量仍待证。")
    table(("层级","3510 KiB","2201 KiB"), ((level,amount,mem["DAV_2201_KiB"].get(level,"—"))
          for level,amount in mem["A5_KiB"].items()))
    table(("计划","最高地址末端 B","可用 B","剩余 B","状态"), ((name,row["high_water_B"],
          row["usable_B"],row.get("margin_B","—"),row["status"]) for name,row in mem["plans"].items()))
    paragraph(f"SIMT 每 AIV 寄存器 {mem['simt_rf_B']:,} B，{mem['schedulers']} 个 warp scheduler，"
              f"每 warp {mem['warp_threads']} 线程。DCache 分区 KiB 对应剩余 UB 字节为 "
              f"`{mem['dcache_to_user_B']}`。UB bank/subbank/group 分别为 "
              f"{mem['bank']['banks']}/{mem['bank']['subbanks']}/{mem['bank']['groups']}。"
              "缺少精确地址映射和冲突端口证据，不计经验惩罚。")
    paragraph("3510 上 GM 经 MTE2 进入 L1，再由 MTE1 送入 L0A/B。"
              "允许 L0C→UB 随路转换和 L1↔UB，拒绝 GM→L0A/B 及 L1→GM。NDDMA 用于规则重排读。"
              "L2 和逻辑 GM 请求与强制 HBM 分账，只有全部合法预存位置和在途容量已证时才使用容量切割。")
    paragraph(f"Regbase 从 EST 解析并逐项匹配 {isa['documented_rows']} 条公开组合，VL={isa['vl_B']} B。"
              f"每周期 R+W≤{isa['max_read_vl']} VL、W≤{isa['max_write_vl']} VL、"
              f"寄存器写回≤{isa['max_reg_writes']}。单指令并行度乘最大发射槽数给出乐观吞吐，"
              "依赖延迟与混合发射重叠未估填。")
    keys = ("Add|fp16|fp16","Exp|fp32|fp32","Div|fp32|fp32","ReduceSum|fp32|fp32",
            "ReduceMax|fp32|fp32","Cast|fp32|bf16")
    table(("指令","单指令元素/周期","槽数","元素宽度 B"), ((key.replace("|","/"),rate.elements_per_cycle,
          rate.slots,rate.width_B) for key in keys for rate in (isa["table"][key],)))
    paragraph("## 4. 独立执行契约和全图证书")
    paragraph("每一层仅新增约束，求解器显式检查包含关系和端点，继承合法父证书。"
              "Global 仍要求固定数值编码和冷权重信息必要性，不能扩展到任意预计算、压缩或权重别名。")
    previous = set()
    for key, row in t.items():
        constraints = row["contract"].constraints
        paragraph(f"**{key} · {fmt(row['lower_ms'],10)} ms**　"+
                  "，".join(s for s in constraints if s not in previous))
        previous = set(constraints)
    table(("守恒量","值"), ((name,f"{value:,}") for name,value in w.items()))
    paragraph("令 R 为设备数、C 为公共权重、E 为每专家字节、A 为系统最低活跃层专家数、H 为完整词表、B 为单域带宽。"
              "Global 为 (C+AE+H)/(RB)，Semantic 为 (RC+AE+H)/(RB)，Partition 为 "
              "(C+ceil(A/R)E+H/R)/B。ABI 在同端点取独立合法证书最大值。")
    paragraph(f"已知固定 Cube 部分 {fmt(comp['static']['lower_ns']/1000)} μs。"
              f"加入路由守恒后 {fmt(comp['route_free']['lower_ns']/1000)} μs，"
              f"附加有效 LI、SFA 候选条件后 {fmt(comp['scenario']['lower_ns']/1000)} μs。"
              "后二者共享 Cube 发射池。LI/SFA 情景未并入主界。")
    table(("工作","模式","FLOP","单项 μs"), ((e.name,e.resource,f"{e.quantity:,}",
          decimal(comp["individual_us"].get(e.name))) for e in comp["work"]))
    paragraph(comp["basis"]+" "+comp["scenario_only"]+"。未定价项为 "+"、".join(comp["static"]["unknown"])+"。")
    paragraph("## 5. K17、B8 和因果切点")
    paragraph(f"K17 {k['geometry']['tile_count']} 个等长 tile，固定波次 "
              f"{cert['proof_classes'][PATH]['K17_equal_tile_waves']}，每最忙 lane 至少 "
              f"{cert['proof_classes'][PATH]['K17_cycles']} 个 Cube 周期。"
              f"冷权重耗时下界 {fmt(k['weight_hbm_us'],5)} μs。"
              "链式下界取 Gather + max(冷权重, Cube 波次) + Exchange。")
    paragraph(f"每 token 至少有 {n['min_remote_per_token']} 个远端专家。"
              f"系统平均保证最热 rank 至少 {n['moe_min_remote_rows_rank']:,} 条返回，"
              f"即 {n['moe_min_remote_return_bytes']:,} B。固定 Dispatch {n['dispatch_B']:,} B，"
              f"合并 K17 共 {n['abi_min_tx_bytes']:,} B。逐专家 BF16 返回协议与定向带宽均为条件。")
    table(("GB/s","Gather μs","Exchange μs","K17 μs","最低 TX μs"), ((g,fmt(r["gather_us"]),
          fmt(r["exchange_us"]),fmt(r["chain_us"]),fmt(p["network"][g]["abi_min_tx_us"])) for g,r in p["k17"].items()))
    table(("rank","Gather 共同祖先","Exchange 共同祖先","遗漏早期 tile"), (
          (rank,c["k17_all_gather"]["common_ancestors"],c["k17_all_to_all"]["common_ancestors"],
           c["k17_all_gather"]["excluded_tiles"]) for rank,r in p["applied_queues"].items() for c in (r["cuts"],)))
    paragraph(f"排除项均为无静态权重的 mhc_boundary。仅 Exchange 候选 {fmt(cut['exchange_only_ms'],9)} ms，"
              f"完整前缀候选 {fmt(cut['full_prefix_ms'],9)} ms。**两项均未签入正式下界**。"
              "还需核实编译后二进制访存及完成顺序、跨切点预取、旁路实际生效与 TX 完成。")
    paragraph("## 6. P4 同窗回执与 P9-B 反事实")
    paragraph("P4 使用历史公共权重桥接、完整词表和冷 seed、LI、唯一 KV 条件。"
              "KDA 仅写 factors，完整状态回放在主图外。P9-B 迁移列使用相同路由与分片词表，"
              "缺少同窗 P9-B 观测，保留 unpaired。")
    table(("Step","最热 rank 活跃层专家数","P4 L ms","P4 U ms","P4 封顶","迁移冷权重 ms",
           "加冷 seed/LI/SFA ms","迁移 B8 TX μs","迁移状态"), (
        (r["step"],max(r["active"].values()),fmt(r["lower_ms"]),fmt(r["comparison"]["value_ms"]),
         decimal(r["comparison"]["speedup_ceiling"],2),fmt(x["cold_weight_lower_ms"]),
         fmt(x["cold_seed_li_sfa_ms"]),fmt(x["b8_tx_us"]),x["status"])
        for r,x in zip(p["p4"]["windows"],p["p4"]["p9b_counterfactual"],strict=True)))
    summary = p["p4"]["summary"]
    paragraph(f"P4 逐窗检查状态 {summary['status']}。先分别取中位数再相除为 "
              f"{fmt(summary['ratio_of_medians'])}，逐窗相除后取中位数为 {fmt(summary['median_of_ratios'])}。"
              "出现 U 或预测值低于 L 时保留负残差，返回 BOUND_VIOLATION。")
    paragraph("## 7. 算子资源图与条件下界示例")
    paragraph("示例按固定算法的整块阶段依赖求最长路径，再与每资源工作量守恒取最大值。"
              "下表是独立算例，不能累计成 P9-B 时延。并行分支和完整事件边见 JSON 的 operators.events.after。"
              "DT 使用声明的定向带宽，PR 未声明同一拓扑，通信项保持符号。— 表示没有可定价的分量。")
    paragraph("单个阶段按 FLOP/算力、字节/带宽或元素数/(核数 × 每槽吞吐 × 槽数 × 频率) 计时。"
              "同一 Cube 发射池各模式累加。表内主导项限于已定价资源，path 表示事件依赖路径。")

    def dominant(row):
        names = row.get("dominant", [])
        return "、".join(r.removeprefix("shared_") for r in names if r != "critical_path") or (
            "path" if names else "—")

    table(("算子","算例契约","资源与通路","首要切分检查","DT32 μs","PR32 μs","DT/PR 主导项"), (
        (op,row["scope"],"、".join(dict.fromkeys(e.resource+("("+e.route+")" if e.route else "")
          for e in row["events"])),row["tile_limit"],
         *(decimal(v/1000 if v is not None else None) for key in ("DT32","PR32")
           for v in (row["bounds"][key]["lower_ns"],)),
          " / ".join(dominant(row["bounds"][key]) for key in ("DT32","PR32")))
        for op,row in cert["operators"].items()))
    paragraph("## 8. 证据边界与复现")
    paragraph("，".join(f"{k} = {v}" for k,v in cert["evidence_grades"].items())+"。")
    paragraph(f"无条件物理时间界 {HARD} 当前为 {cert['proof_classes'][HARD]['status']}。"
              "实测带宽、争用 alpha、启动成本和 llm-sim 效率系数不参与证明。"
              "下列内部容量仍未定价，已知数值松弛界继续有效。")
    paragraph("、".join(cert["internal_symbolic"]))
    diag = cert["hardware_references"]["diagnostics_only"]
    fit = diag["fitted"]
    paragraph(f"隔离审计项。{diag['sku']} 单流 L2 驻留拐点约 {diag['residency_knee_B']//2**20} MiB，"
              f"实测读写分别为 {fmt(Fraction(diag['l2_read_Bps'],TERA),2)} 和 "
              f"{fmt(Fraction(diag['l2_write_Bps'],TERA),2)} TB/s。"
              f"EST 另有争用系数 {fmt(fit['alpha'],1)} 与启动项 {fmt(fit['launch_floor_us'],1)} μs。"
              "这些数字仅供溯源。INI 内部通路原值见 hardware_references.ini_paths_audit_only，"
              "缺少并发、方向和单位的上界证明。")
    table(("依据","定位"),cert["references"].items())
    table(("算子源码，根目录 examples/operators","证据行号"), ((key,", ".join(map(str,v["lines"])))
          for key,v in p["sources"].items()))
    paragraph("复现命令为 `python -X utf8 -B simulator/mk-sim/run_a5_theory_v7.py`。"
              "使用 CANNBOT_OPS_ROOT 指定独立 CANNBot 工作树的 ops 目录。所有计算均在本地 CPU 完成。")
    return "\n".join(lines)
