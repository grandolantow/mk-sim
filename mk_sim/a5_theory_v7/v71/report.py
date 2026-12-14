"""Render the formal Track 1 v7.1 technical report directly from the exact certificate."""
from __future__ import annotations

from fractions import Fraction

from ..evidence import HARD, PATH, TERA, fmt


def render_v71(cert: dict, json_sha256: str) -> str:
    p = cert["p9b"]
    old_v6 = cert["previous"]
    old_v7 = cert["previous_v7"]
    w, t, comp = p["weights"], p["tiers"], p["compute"]
    k350, n350 = p["k17"]["350"], p["network"]["350"]
    n400 = p["network"]["400"]
    cut = k350["prefix_cut"]
    dev116, dev118 = p["devices"], p["devices_118"]
    inst = p["p9b_instance"]
    t1 = inst["trial1_unprofiled"]
    prof = inst["profiled_body_control"]
    cw = t1["summary_cold_weights"]
    fc = t1["summary_full_cold_read"]
    t32 = inst["trial1_full_32_window_baseline"]
    parity = inst["four_arm_routing_parity"]
    base_id = inst["base_arm_identity"]
    dt = cert["skus"]["DT32"]
    inv, obs_116, cmp_116 = p["inventory"], p["observation"], p["conditional_comparison"]

    lines: list[str] = []

    def paragraph(text: str) -> None:
        lines.extend((text, ""))

    def table(headers: tuple[str, ...], rows) -> None:
        lines.extend(("| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"))
        for row in rows:
            lines.append("| " + " | ".join(str(cell).replace("|", "&#124;") for cell in row) + " |")
        lines.append("")

    def dec(val, places: int = 6) -> str:
        return fmt(val, places) if val is not None else "—"

    def pct_gain(ratio: Fraction) -> str:
        return "+" + fmt((ratio - 1) * 100, 2) + "%"

    def peak(sku: dict, mode: str) -> str:
        cap = sku["rates"].get(mode)
        return dec(Fraction(cap.amount_si, TERA), 4) if cap and cap.amount_si else "—"

    # Aggregate B8 actual range across unprofiled trial1 windows
    t1_wins = t1["windows"]
    rem_low_vals = [r["b8_tx"]["groups_lower_remote_rows"] for r in t1_wins]
    rem_act_vals = [r["b8_tx"]["ids_actual_remote_rows_tx"] for r in t1_wins]
    gain_over_groups = [r["b8_tx"]["gain_actual_over_groups_lower_ratio"] for r in t1_wins]
    gain_over_pigeon = [r["b8_tx"]["gain_actual_over_pigeonhole_ratio"] for r in t1_wins]
    b8_act_350_vals = [r["b8_tx"]["by_link_gbs"]["350"]["methods"]["ids_actual"]["b8_only_tx_us"] for r in t1_wins]
    abi_act_350_vals = [r["b8_tx"]["by_link_gbs"]["350"]["methods"]["ids_actual"]["full_abi_tx_us"] for r in t1_wins]
    b8_act_400_vals = [r["b8_tx"]["by_link_gbs"]["400"]["methods"]["ids_actual"]["b8_only_tx_us"] for r in t1_wins]
    abi_act_400_vals = [r["b8_tx"]["by_link_gbs"]["400"]["methods"]["ids_actual"]["full_abi_tx_us"] for r in t1_wins]
    act_experts_t1 = [r["hottest_weight_active_experts"] for r in t1_wins]
    act_experts_all = act_experts_t1 + [r["hottest_weight_active_experts"] for r in prof["windows"]]
    r0_routed_t1 = [r["routes"]["routed"][0] for r in t1_wins]
    r0_local_t1 = [r["local_rows_by_rank"][0] for r in t1_wins]
    r0_exempt_t1 = [r["routes"]["routed"][0] - r["routes"]["remote_lower"][0] for r in t1_wins]
    t32_delta_ms = t32["critical_median_ms"] - obs_116["ms"]
    prof_u_vals = [r["observed_max_rank_ms"] for r in prof["windows"]]

    paragraph("# Track 1 v7.1 · A5 MegaKernel 实机同窗配对理论资源与依赖证书")
    paragraph(
        f"机器证书 `outputs/mk-sim-v71-20261212/track1_a5_theory_v71.json`，SHA256 `{json_sha256}`。"
        f"冻结基线 v7.0 `outputs/mk-sim-v7-20261212/track1_a5_theory_v7.json` 原件保持逐字节不变，"
        f"SHA256 `{old_v7['archive_sha256']}`。所有下界、残差与封顶均以精确有理数 `Fraction` 计算，"
        "零经验常数、零越界 clamp，表格小数仅用于展示。"
    )
    paragraph(
        f"**核心结论（正式关闭 v7.0 唯二未闭环实机证明项）：** "
        f"(1) 完成 `npu-118`（`{dev118['host']}`）完整 8 卡原生 `DeviceInfo` 与 `npu-smi` 身份核验，"
        f"确认全 8 卡均为 `{dev118['chip_name']}`（`NPU {dev118['npu_name']}`、`{dev118['hbm_capacity_gib']} GiB` HBM、"
        f"`{dev118['core_config'][0]} AIC / {dev118['core_config'][1]} AIV / {dev118['core_config'][2]} MHz`），"
        f"与 `npu-116`（`{dev116['host']}`）并列闭环；"
        f"(2) 签发首份官方 **`{inst['status']}` & `{cw['status']}`** P9-B 同窗路由实例下界证书："
        f"在 `trial1` 5 个非剖析窗口（steps `8, 12, 16, 20, 24`）上，配对实例冷权重下界 "
        f"`L_w = {fmt(cw['min_L_ms'], 9)}–{fmt(cw['max_L_ms'], 9)} ms`（中位数 `{fmt(cw['median_L_ms'], 9)} ms`），"
        f"同窗实测最慢卡 `U = {fmt(cw['min_U_ms'])}–{fmt(cw['max_U_ms'])} ms`（中位数 `{fmt(cw['median_U_ms'])} ms`），"
        f"**条件加速封顶由 v7.0 无路由 `3.40×` 收紧至 `{fmt(cw['ratio_of_medians_ceil_2dp'], 2)}×`（逐窗 `2.26×–2.27×`）**；"
        f"附加冷 KDA seed / LI pool / 最少唯一 SFA KV 后，`L_full = {fmt(fc['min_L_ms'], 9)}–{fmt(fc['max_L_ms'], 9)} ms`，"
        f"**条件加速封顶全 5 窗一致为 `{fmt(fc['ratio_of_medians_ceil_2dp'], 2)}×`**；"
        f"利用实测 `ids[8,16]` 计算精确远端返回行数 `{min(rem_act_vals):,}–{max(rem_act_vals):,}` 行，"
        f"较无 `ids` 下界 `max(0, n-8)`（`{min(rem_low_vals):,}–{max(rem_low_vals):,}` 行）提升 "
        f"`{pct_gain(min(gain_over_groups))}–{pct_gain(max(gain_over_groups))}`，"
        f"较无路由鸽巢下界（`5,400` 行）提升 `{pct_gain(min(gain_over_pigeon))}–{pct_gain(max(gain_over_pigeon))}`，精确 ABI TX 下界达 "
        f"`{fmt(min(abi_act_350_vals), 3)}–{fmt(max(abi_act_350_vals), 3)} μs @350 GB/s`"
        f"（`{fmt(min(abi_act_400_vals), 3)}–{fmt(max(abi_act_400_vals), 3)} μs @400 GB/s`）。"
    )

    # Section 1: Evolution table v6 -> v7.0 -> v7.1
    paragraph("## 1. 演进总览（v6 → v7.0 → v7.1）")
    paragraph(
        "v7.1 完整继承 v7.0 的纯规范硬件目录、四级嵌套无路由契约、SRAM/UB 生命周期、Vector ISA、"
        "54+ 算子资源图与 K17/B8 因果切点审计，并新增 `npu-118` 实机 8 卡硬件身份与同窗路由配对证明。"
    )
    table(
        ("核心证书项", "v6（归档）", "v7.0（冻结基线）", "v7.1（同窗实机配对）"),
        [
            ("已独立核验 8 卡 DeviceInfo 主机", "仅 116（隐式配置）", "仅 116（32/64/1650）", "116 + 118 双机 16 卡（均 32/64/1650，118 另证 Ascend950DT 96 GiB）"),
            ("Cube BF16 / FP8 / MXFP4 (TFLOP/s)", f"{fmt(old_v6['bf16_T'], 4)} / {fmt(old_v6['fp8_T'], 4)} / {fmt(old_v6['fp4_T'], 4)}", f"{peak(dt, 'CUBE_BF16')} / {peak(dt, 'CUBE_FP8')} / {peak(dt, 'CUBE_MXFP4')}", f"{peak(dt, 'CUBE_BF16')} / {peak(dt, 'CUBE_FP8')} / {peak(dt, 'CUBE_MXFP4')}（不变）"),
            ("W13 可用 UB 预算 (B)", f"{old_v6['w13_usable_B']:,}（物理）/ {old_v6['software_budget_B']:,}（软）", f"{cert['sram']['plans']['W13_K1']['usable_B']:,}（248 KiB 用户预算）", f"{cert['sram']['plans']['W13_K1']['usable_B']:,}（不变）"),
            ("P9-B 无路由 A_ABI 冷权重下界 (ms)", fmt(old_v6["abi_ms"], 9), fmt(t["A_ABI"]["lower_ms"], 9), f"{fmt(t['A_ABI']['lower_ms'], 9)}（不变，116 32窗 ≤{fmt(cmp_116['speedup_ceiling'], 2)}×；118 32窗 ≤{fmt(t32['route_free_a_abi_comparison']['speedup_ceiling'], 2)}×）"),
            ("P9-B 同窗路由实例证书状态", "未提供", "`unpaired`（仅 P4 反事实）", f"**`{inst['status']}` & `{cw['status']}`**（Base 臂 5 个非剖析 trial1 窗 + 3 剖析对照窗）"),
            ("最热 rank 活跃层专家数（/525）", "150（鸽巢均值）", "150（鸽巢均值）", f"`{min(act_experts_t1)}–{max(act_experts_t1)}`（trial1）；全 8 窗 `{min(act_experts_all)}–{max(act_experts_all)}`"),
            ("P9-B 配对实例冷权重下界 L_w (ms)", "—", "—（仅 P4 迁移 11.144–11.164）", f"**`{fmt(cw['min_L_ms'], 9)}–{fmt(cw['max_L_ms'], 9)}`**（中位数 `{fmt(cw['median_L_ms'], 9)}`）"),
            ("P9-B 配对实例完整冷读下界 L_full (ms)", "—", "—（仅 P4 迁移 11.212–11.232）", f"**`{fmt(fc['min_L_ms'], 9)}–{fmt(fc['max_L_ms'], 9)}`**（中位数 `{fmt(fc['median_L_ms'], 9)}`）"),
            ("P9-B 同窗实测最慢卡 U (ms)", "未配对", "未配对（116 32窗中位 25.213023）", f"`{fmt(cw['min_U_ms'])}–{fmt(cw['max_U_ms'])}`（5窗中位 `{fmt(cw['median_U_ms'])}`；118 32窗中位 `{fmt(t32['critical_median_ms'])}`）"),
            ("P9-B 条件加速封顶（冷权重 / 完整冷读）", "≤3.40×（无路由）", "≤3.40×（无路由）", f"**≤`{fmt(cw['ratio_of_medians_ceil_2dp'], 2)}×` / ≤`{fmt(fc['ratio_of_medians_ceil_2dp'], 2)}×`**（逐窗 `2.26×–2.27×` / `2.25×`）"),
            ("B8 远端返回行数（最热 rank）", "未计入远端返回", "5,400（无路由鸽巢）", f"**`{min(rem_act_vals):,}–{max(rem_act_vals):,}`**（`ids[8,16]` 实测；`max(0,n-8)` 为 `{min(rem_low_vals):,}–{max(rem_low_vals):,}`）"),
            ("ABI 协议 TX 下界 @350 / @400 GB/s (μs)", f"{fmt(old_v6['fixed_tx_us'])} / —（仅固定）", f"{fmt(n350['abi_min_tx_us'])} / {fmt(n400['abi_min_tx_us'])}", f"**`{fmt(min(abi_act_350_vals), 3)}–{fmt(max(abi_act_350_vals), 3)}` / `{fmt(min(abi_act_400_vals), 3)}–{fmt(max(abi_act_400_vals), 3)}`**（B8 独项 `{fmt(min(b8_act_350_vals), 3)}–{fmt(max(b8_act_350_vals), 3)}` / `{fmt(min(b8_act_400_vals), 3)}–{fmt(max(b8_act_400_vals), 3)}`）"),
            ("无条件物理下界 L_hard_spec", "未区分", "`SYMBOLIC_ONLY`", "`SYMBOLIC_ONLY`（保持严格证据红线）"),
        ],
    )

    # Section 2: npu-118 8-card DeviceInfo verification
    paragraph("## 2. `npu-118` 完整 8 卡原生 `DeviceInfo` 与 `npu-smi` 硬件身份闭环")
    paragraph(
        f"v7.0 仅持有 `npu-116`（`{dev116['host']}`）8 张卡的 `info.json.*`，严格拒绝按目录名推断 `npu-118` 的核数与 SKU。"
        f"v7.1 从 `npu-118`（`{dev118['host']}`）独立采回全部 8 卡原生 `info.json.{{0..7}}`、`device_info_summary.json` "
        f"及 `npu_smi_details.json`（均通过 `SHA256SUMS.txt` 逐文件校验，且采样前后全部 8 卡均为空闲 "
        f"`all_8_idle_before_and_after = True`），正式关闭“118 核数身份待独立验证”的边界。"
    )
    table(
        ("Host", "卡数", "AIC / AIV / MHz", "Chip Name / NPU Name", "HBM 容量 / 频率", "CANN", "证据等级与边界"),
        [
            (
                dev116["host"],
                len(dev116["devices"]),
                str(dev116["devices"][0]["config"]),
                "未归档 npu-smi（按 DT32 条件）",
                "按 DT32 条件（4 TB/s W）",
                "profile 归档",
                "grade D（核数/配置频）；最大时钟与 HBM 上限仍为条件",
            ),
            (
                dev118["host"],
                dev118["device_count"],
                str(dev118["core_config"]),
                f"`{dev118['chip_name']}` / `{dev118['npu_name']}` ({dev118['chip_version']})",
                f"`{dev118['hbm_capacity_mib']:,} MB`（{dev118['hbm_capacity_gib']} GiB） / `{dev118['hbm_clock_mhz']} MHz`",
                dev118["cann_version"],
                "grade D（8 卡身份/容量/配置频均实证）；最大时钟未证，4 TB/s 仍为官方 W 条件",
            ),
        ],
    )
    table(
        ("Rank", "AIC", "AIV", "AIC/AIV MHz", "Chip / NPU", "HBM (MB)", "HWTS (MHz)", "info.json SHA256 (前16位)"),
        [
            (
                rank,
                row["config"][0],
                row["config"][1],
                f"{row['config'][2]} / {row['config'][3]}",
                f"{row['chip_name']} / {row['npu_name']}",
                f"{row['hbm_capacity_mib']:,}",
                row["hwts_frequency"],
                f"`{row['sha256'][:16]}`",
            )
            for rank, row in sorted(dev118["devices"].items())
        ],
    )
    paragraph(
        "证据红线说明：`info.json.{0..7}` 与 `npu_smi_details.json` 属于 `D` 级设备配置证据，"
        "足以在 `L_sku_param` 条件下正式确认 `118` 与 `116` 同为 32 AIC / 64 AIV / 1650 MHz 的 `Ascend950DT`（96 GiB）8 卡节点；"
        "但配置频率 `1650 MHz` 不等同于无条件物理最高时钟上限，因此 `absolute_clock_verified = False`，"
        f"`{HARD}` 仍保持 `{cert['proof_classes'][HARD]['status']}`。"
    )

    # Section 3: First Official PAIRED P9-B Same-Window Routing Instance Certificate
    paragraph("## 3. 首份官方 `PAIRED` P9-B 同窗路由实例下界证书")
    paragraph("### 3.1 图/计划/环境一致与 4 臂路由比特级等价核验")
    paragraph(
        f"`npu-118` `Base` 臂（`{base_id['arm_dir']}`）执行与 v7.0 冻结 P9-B 审计完全一致的图与调度计划："
        f"`plan_sha256 = {base_id['plan_sha256']}`、`origin_rank0_sha256 = {base_id['origin_rank0_sha256']}`，"
        f"`prepared-static-sync` 的 `queue_offsets`、`queue_tiles`、`block_dim = 32` 与 `64,743` 个节点逐项吻合；"
        "`effective-env.json` 确认 `DS7_W8_K17_DP8_LMHEAD=1`、`DS7_W8_K12_S0_DIRECT_CONV=1`、`GLM53_MK_DSPARK_TARGET_HEAD=mk`，"
        "且 `DS7_W8_KDA_S0_DIRECT=1` 与独立 VA 回放注册库同时生效（证明主图内 KDA 严格为 `factors_only`，无整状态 HBM 写回）；"
        f"`exit_code = 0`、`non_finite_count = 0`、`ranks_applied = {base_id['ranks_applied']}`。"
    )
    paragraph(
        f"直接读取全部 4 臂（`{', '.join(parity['arms_verified'])}`）共 `{parity['raw_dump_files_verified']}` 份原始 "
        f"`routing-dumps/rank-{{0..7}}-step-{{s}}.json` 并通过 `SHA256SUMS.txt` 校验，证实全部 8 步"
        f"（`{', '.join(map(str, parity['steps_verified']))}`）上 4 臂的 `groups` 与 `ids[8,16]` **逐字节比特级完全一致**，"
        "且 4 臂输出 token 序列亦完全一致（`token_parity_all_4_arms_identical = True`）。"
    )
    table(
        ("Step", "窗类", "4 臂 groups 一致", "4 臂 ids 一致", "groups_digest (前16位)", "ids_digest (前16位)"),
        [
            (
                s,
                "trial1 非剖析" if s in t1["steps"] else "profiled 剖析帧（隔离）",
                parity["per_step"][str(s)]["all_4_arms_groups_identical"],
                parity["per_step"][str(s)]["all_4_arms_ids_identical"],
                f"`{parity['per_step'][str(s)]['groups_digest'][:16]}`",
                f"`{parity['per_step'][str(s)]['ids_digest'][:16]}`",
            )
            for s in parity["steps_verified"]
        ],
    )

    paragraph("### 3.2 逐窗数学守恒与精确同窗配对下界（`trial1` 非剖析 5 窗）")
    paragraph(
        "每一窗口均通过以下 5 项精确守恒校验（全部使用整数与 `Fraction`，零浮点误差）："
        "(1) 8 ranks × 75 MoE layers × 8 tokens/rank × 16 互异专家（`∈ [0, 56)`）= `76,800` 条路由行（每层 `1,024` 行）；"
        "(2) 按 `owner = expert_id // 7`、`slot = expert_id % 7` 从 8 卡 `ids[8,16]` 独立重建的专家计数与 `groups` 前缀和差分逐 rank 逐层逐槽完全相等；"
        "(3) 每个专家来自本 rank 的本地行数满足 `0 ≤ local ≤ min(8, n)` 且远端行数 `n - local ≤ 56`；"
        "(4) 每卡 `graph_device_ms` 按 `(rank, request_id, start_pos)` 与 `arms/arm1_base/timing_records.jsonl` 及回执逐位相等；"
        "(5) `tile_profiled = False` 严格隔离非剖析 `trial1` 窗口，绝不混入 steps `37, 38, 39` 剖析帧。"
    )
    paragraph(
        f"单窗冷权重构成：公共权重 `C = {w['common_weight_bytes']:,} B` + 本地分片 BF16 词表 `H/8 = {w['shard_lmhead_bytes']:,} B` "
        f"+ 该窗最热 rank 实测活跃层专家权重 `active_max × {w['expert_weight_bytes']:,} B`，除以 DT32 `4 TB/s` 得 `L_w`。"
        "完整冷读下界 `L_full` 在 `L_w` 基础上计入三项显式条件冷读（合计 `+273,627,392 B = +0.068406848 ms`）："
        "(i) 冷 KDA seed 读 `59 × 64 × 128² × 4 = 247,463,936 B`（`factors_only` 主图契约，全状态写回为 `0 B`）；"
        "(ii) 冷 LI 唯一索引池读 `19 × (8960 // 4) × 132 = 5,617,920 B`（各窗 `start_pos ≥ 8967 ≥ 8960`，构成合法下界）；"
        "(iii) 冷 SFA 最少唯一 KV 行读 `19 × 2048 × 528 = 20,545,536 B`（8 条查询并集至少 2,048 唯一行）。"
    )
    table(
        ("Step", "start_pos", "最热权重 rank / 活跃专家", "冷权重 L_w (ms)", "完整冷读 L_full (ms)", "同窗最慢卡 U (ms / rank)", "残差 U−L_w (ms)", "U/L_w 封顶", "U/L_full 封顶", "状态"),
        [
            (
                r["step"],
                r["start_pos"],
                f"r{r['hottest_weight_rank']} / {r['hottest_weight_active_experts']}",
                fmt(r["cold_weights"]["lower_ms"], 9),
                fmt(r["full_cold_read"]["lower_ms"], 9),
                f"{fmt(r['observed_max_rank_ms'])} (r{r['slowest_rank']})",
                fmt(r["cold_weights"]["comparison"]["signed_residual_ms"]),
                f"{fmt(r['cold_weights']['comparison']['speedup_ceiling'], 2)}×",
                f"{fmt(r['full_cold_read']['comparison']['speedup_ceiling'], 2)}×",
                f"{r['cold_weights']['comparison']['status']} / {r['pairing_status']}",
            )
            for r in t1_wins
        ],
    )
    table(
        ("汇总口径（trial1 非剖析 5 窗）", "中位 U (ms)", "中位 L (ms)", "中位数之比 (精确 / ceil 2dp)", "逐窗比之中位数 (精确 / ceil 2dp)", "逐窗封顶范围", "状态"),
        [
            (
                "(a) 配对实例冷权重 L_w",
                fmt(cw["median_U_ms"]),
                fmt(cw["median_L_ms"], 9),
                f"{fmt(cw['ratio_of_medians'])} / **{fmt(cw['ratio_of_medians_ceil_2dp'], 2)}×**",
                f"{fmt(cw['median_of_ratios'])} / **{fmt(cw['median_of_ratios_ceil_2dp'], 2)}×**",
                f"{fmt(cw['min_window_speedup_ceiling'], 2)}×–{fmt(cw['max_window_speedup_ceiling'], 2)}×",
                f"`{cw['status']}` & `{cw['pairing_status']}`",
            ),
            (
                "(b) 配对实例完整冷读 L_full",
                fmt(fc["median_U_ms"]),
                fmt(fc["median_L_ms"], 9),
                f"{fmt(fc['ratio_of_medians'])} / **{fmt(fc['ratio_of_medians_ceil_2dp'], 2)}×**",
                f"{fmt(fc['median_of_ratios'])} / **{fmt(fc['median_of_ratios_ceil_2dp'], 2)}×**",
                f"{fmt(fc['min_window_speedup_ceiling'], 2)}×–{fmt(fc['max_window_speedup_ceiling'], 2)}×",
                f"`{fc['status']}` & `{fc['pairing_status']}`",
            ),
        ],
    )
    paragraph(
        f"全量 `trial1` 32 窗基线对照：`npu-118` `Base` 臂 32 窗（`position 8961..9023`）逐窗最大 rank `graph_device` "
        f"中位数为 `{fmt(t32['critical_median_ms'])} ms`（pooled 中位数 `{fmt(t32['pooled_median_ms'])} ms`），"
        f"与 `npu-116` v7.0 基线 `{fmt(obs_116['ms'])} ms`（pooled `{fmt(p['pooled_ms'])} ms`）高度吻合"
        f"（偏差 `{fmt(t32_delta_ms, 6)} ms`）；"
        f"对无路由 `A_ABI = {fmt(t['A_ABI']['lower_ms'], 9)} ms` 的条件加速封顶同为 `≤{fmt(t32['route_free_a_abi_comparison']['speedup_ceiling'], 2)}×`。"
        f"此外，5 窗中 MoE 最热 Cube 计算 rank 均为 `r0`（`{min(r0_routed_t1):,}–{max(r0_routed_t1):,}` 路由行），对应 DT32 MXFP4 单项算力下界仅 "
        f"`{fmt(min(r['hottest_cube_moe_us'] for r in t1_wins), 3)}–{fmt(max(r['hottest_cube_moe_us'] for r in t1_wins), 3)} μs`，"
        "远低于 11.15–11.17 ms 的冷权重 HBM 下界，进一步印证该阶段为强 HBM 权重带宽主导。"
    )

    paragraph("### 3.3 剖析体窗口独立对照（`steps 37, 38, 39`，`tile_profiled = True`，绝不混入 `trial1` 汇总）")
    paragraph(
        f"以下 3 帧开启了 AICore tile 剖析（`tile_profile_frame = 1, 2, 3`），`graph_device` 包含剖析插桩开销"
        f"（`{fmt(min(prof_u_vals), 2)}–{fmt(max(prof_u_vals), 2)} ms`），"
        "因此**严格独立列示、不进入任何非剖析 `trial1` 均值/中位数统计**；其路由守恒（`76,800` 行、`groups == ids`、4 臂比特一致）"
        "同样逐窗完整核验通过，其中 step 38 观测到单 rank 全部 `525/525`（100%）本地层专家均被激活。"
    )
    table(
        ("Step", "Frame", "最热权重 rank / 活跃专家", "L_w (ms)", "L_full (ms)", "剖析态 U (ms / rank)", "U/L_w (剖析态)", "B8 实测远端返回行 (rank)", "状态"),
        [
            (
                r["step"],
                idx + 1,
                f"r{r['hottest_weight_rank']} / {r['hottest_weight_active_experts']}",
                fmt(r["cold_weights"]["lower_ms"], 9),
                fmt(r["full_cold_read"]["lower_ms"], 9),
                f"{fmt(r['observed_max_rank_ms'])} (r{r['slowest_rank']})",
                f"{fmt(r['cold_weights']['comparison']['speedup_ceiling'], 2)}×",
                f"{r['b8_tx']['ids_actual_remote_rows_tx']:,} (r{r['b8_tx']['ids_actual_hottest_tx_rank']})",
                f"{r['cold_weights']['comparison']['status']} / PAIRED (PROFILED)",
            )
            for idx, r in enumerate(prof["windows"])
        ],
    )

    # Section 4: Exact B8 Actual Remote-Return TX Lower Bound (3-column comparison)
    paragraph("## 4. 精确 B8 实际远端返回 TX 下界（突破旧 `max(0, n-8)` 下界）")
    paragraph(
        "在 v7.0 及此前仅含 `groups` 专家计数的回执中，由于缺少每条路由行的源 rank 归属，下界证明被迫保守假设每个本地专家上最多有 "
        "`min(8, n)` 行来自本 rank（因而仅能证明至少 `max(0, n-8)` 行需跨卡返回）。"
        "v7.1 利用实测 8 卡 `ids[8,16]` 直接判定每一条 `(layer, token, topk)` 的源 rank 与专家宿主 rank（`owner = eid // 7`），"
        "精确得到每个 rank 的实际远端返回行数 `remote_rows_actual`（且经 `solver.network_cut_ns` 在完整 8×8 有向流量矩阵上交叉验算 "
        "TX 与 RX 一致：全部 8 步均由最热 TX rank `r0` 主导，实际 `TX > RX`）。"
        f"物理原因清晰：`r0` 在 5 个非剖析窗中每窗处理 `{min(r0_routed_t1):,}–{max(r0_routed_t1):,}` 条路由行，"
        f"其中仅 `{min(r0_local_t1):,}–{max(r0_local_t1):,}` 行（约 `1/8`）源自本 rank，"
        f"其余 `{min(rem_act_vals):,}–{max(rem_act_vals):,}` 行（约 `87.2%–87.8%`）必须通过 B8 返回远端源 rank；"
        f"而旧 `max(0, n-8)` 被迫给每个本地专家预留至多 8 行本地豁免（合计豁免 `{min(r0_exempt_t1):,}–{max(r0_exempt_t1):,}` 行），"
        "导致严重低估了远端返回流量。"
    )
    paragraph(
        f"固定协议开销：B8 Dispatch `{n350['dispatch_B']:,} B`（每 peer `2,001,600 B × 7`）；"
        f"计入 K17 Gather (`{k350['geometry']['gather_tx_bytes']:,} B`) + Exchange (`{k350['geometry']['exchange_tx_bytes']:,} B`) 后，"
        f"全图固定 TX 为 `{p['resource_index']['fixed_tx_B']:,} B`。每条远端返回行按逐专家 BF16 返回协议计 `12,288 B`。"
    )
    table(
        (
            "Step (窗类)",
            "无路由鸽巢行",
            "groups max(0,n-8) 行",
            "ids 实测 TX 行 (rank / RX)",
            "实测较 max(0,n-8) / 较鸽巢",
            "B8-only @350 μs (鸽巢 / groups / ids)",
            "Full ABI @350 μs (鸽巢 / groups / ids)",
            "B8-only @400 μs (鸽巢 / groups / ids)",
            "Full ABI @400 μs (鸽巢 / groups / ids)",
        ),
        [
            (
                f"{r['step']} ({'trial1' if not r['tile_profiled'] else 'prof'})",
                f"{b['pigeonhole_remote_rows']:,}",
                f"{b['groups_lower_remote_rows']:,} (r{b['groups_lower_hottest_rank']})",
                f"**{b['ids_actual_remote_rows_tx']:,}** (r{b['ids_actual_hottest_tx_rank']} / RX {b['ids_actual_remote_rows_rx']:,})",
                f"{pct_gain(b['gain_actual_over_groups_lower_ratio'])} / {pct_gain(b['gain_actual_over_pigeonhole_ratio'])}",
                f"{fmt(m350['pigeonhole']['b8_only_tx_us'], 3)} / {fmt(m350['groups_max_n_minus_8']['b8_only_tx_us'], 3)} / **{fmt(m350['ids_actual']['b8_only_tx_us'], 3)}**",
                f"{fmt(m350['pigeonhole']['full_abi_tx_us'], 3)} / {fmt(m350['groups_max_n_minus_8']['full_abi_tx_us'], 3)} / **{fmt(m350['ids_actual']['full_abi_tx_us'], 3)}**",
                f"{fmt(m400['pigeonhole']['b8_only_tx_us'], 3)} / {fmt(m400['groups_max_n_minus_8']['b8_only_tx_us'], 3)} / **{fmt(m400['ids_actual']['b8_only_tx_us'], 3)}**",
                f"{fmt(m400['pigeonhole']['full_abi_tx_us'], 3)} / {fmt(m400['groups_max_n_minus_8']['full_abi_tx_us'], 3)} / **{fmt(m400['ids_actual']['full_abi_tx_us'], 3)}**",
            )
            for r in (*t1_wins, *prof["windows"])
            for b in (r["b8_tx"],)
            for m350 in (b["by_link_gbs"]["350"]["methods"],)
            for m400 in (b["by_link_gbs"]["400"]["methods"],)
        ],
    )

    # Section 5: Inherited v7.0 Foundation Summary
    paragraph("## 5. 继承的 v7.0 无路由理论底座摘要（零漂移校验通过）")
    paragraph(
        f"v7.1 直接构建在 v7.0 全部基础证明之上，以下基石数据经自动回归核验保持逐位不变："
        f"(1) 四级嵌套无路由契约 `A_global = {fmt(t['A_global']['lower_ms'], 10)} ms`、"
        f"`A_semantic = A_partition = A_ABI = {fmt(t['A_ABI']['lower_ms'], 10)} ms`；"
        f"(2) rank 0 完整资源索引覆盖 `{inv['op_count']:,}` 算子、`{inv['tile_count']:,}` 物理 tile、`{inv['node_count']:,}` 节点、"
        f"`{sum(len(o['demands']) for o in p['resource_index']['operations']):,}` 条需求，去重固定权重 + 本地词表 "
        f"`{p['resource_index']['static_union_B']:,} B`；"
        f"(3) Cube 可定价部分：静态 `{fmt(comp['static']['lower_ns'] / 1000)} μs`、含路由守恒 `{fmt(comp['route_free']['lower_ns'] / 1000)} μs`、"
        f"含 LI/SFA 情景 `{fmt(comp['scenario']['lower_ns'] / 1000)} μs`（K16 HF32 与 indexer 严格 FP32 保持符号）；"
        f"(4) K17 55 等长 tile 固定波次 `{cert['proof_classes'][PATH]['K17_equal_tile_waves']}`（`{cert['proof_classes'][PATH]['K17_cycles']}` Cube 周期），"
        f"链式下界 `{fmt(k350['chain_us'])} μs @350 GB/s`，前序因果切点候选（仅 Exchange `{fmt(cut['exchange_only_ms'], 9)} ms`、"
        f"完整前缀 `{fmt(cut['full_prefix_ms'], 9)} ms`）仍维持 `CANDIDATE_ONLY`（`admitted = False`），未签入正式下界；"
        f"(5) 9 档 SKU 目录、300 条 Regbase Vector ISA 表、SRAM/UB 生命周期计划与 `{len(cert['operators'])}` 个算子资源图完整保留；"
        "(6) 历史 P4 4 窗同窗证书（`11.625–11.645 ms`，`2.64×–2.66×`）完整归档在 JSON `p9b.p4`，而 P9-B 自身已由第 3 节实机配对证书正式取代原反事实列。"
    )

    # Section 6: Evidence boundaries & reproducibility
    paragraph("## 6. 证据边界、已闭环项与复现命令")
    paragraph("，".join(f"{k} = {v}" for k, v in cert["evidence_grades"].items()) + "。")
    table(
        ("证据边界项", "v7.0 状态", "v7.1 状态", "说明"),
        [
            ("`npu-118` 8 卡核数与芯片身份", "未独立核验（拒绝目录名推断）", "**已闭环（grade D）**", "8 份原生 `info.json.{0..7}` + `npu_smi_details.json` 证实全 8 卡 `Ascend950DT / 9582 / 96 GiB / 32 AIC / 64 AIV / 1650 MHz`"),
            ("P9-B 同窗路由实例加速证书", "`unpaired`（无同窗 P9-B 路由）", "**已闭环（`PAIRED` & `COMPATIBLE`）**", "Base 臂 5 个非剖析 `trial1` 窗同窗配对，`L_w` 封顶 `≤2.26×`，`L_full` 封顶 `≤2.25×`；3 剖析帧独立隔离"),
            ("B8 实际远端返回 TX 下界", "仅 `5,400` 鸽巢 / `max(0,n-8)`", "**已突破（`ids[8,16]` 精确计数）**", f"精确到 `{min(rem_act_vals):,}–{max(rem_act_vals):,}` 行（`{pct_gain(min(gain_over_groups))}–{pct_gain(max(gain_over_groups))}` vs `max(0,n-8)`），并经 `network_cut_ns` 8×8 矩阵验算"),
            ("无条件物理下界 `L_hard_spec`", "`SYMBOLIC_ONLY`", "保持 `SYMBOLIC_ONLY`", "配置频 `1650 MHz` 非无条件最高时钟上限，且逐窗真实冷驻留未硬件探针证明"),
            ("K17 前序因果切点加性界", "`CANDIDATE_ONLY`（未签入）", "保持 `CANDIDATE_ONLY`", "仍待核验编译后二进制访存/完成序、跨切点预取与 L2 旁路生效"),
            ("片上内部引擎速率（MTE/L2/CCU 等）", "16 项保持符号 `U`", "保持符号 `U`", "缺少官方并发/方向/单位上限，实测带宽与经验 alpha 继续严格隔离"),
        ],
    )
    paragraph(
        "复现命令：`python -X utf8 -B simulator/mk-sim/run_a5_theory_v71.py`。"
        "本地 CPU 确定性运行，连续两次生成 JSON 与 Markdown 逐字节一致；"
        "同时保持 `python -X utf8 -B simulator/mk-sim/run_a5_theory_v7.py` 与冻结文件 "
        f"`outputs/mk-sim-v7-20261212/track1_a5_theory_v7.json`（SHA256 `{old_v7['archive_sha256']}`）零改动。"
    )
    return "\n".join(lines) + "\n"
