"""Formatting utilities (console table, Markdown report, JSON) for Track 1 bounds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from mk_sim.schema import UpperBoundReport


def _fmt_sp(val: float | None) -> str:
    if val is None or val <= 0 or val == float("inf"):
        return "—"
    return f"{val:.2f}×"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:+.1f}%"


def format_report_markdown(report: UpperBoundReport) -> str:
    """Render one UpperBoundReport into a clean, readable Markdown section."""
    lines: list[str] = []
    cal_label = f"已校准 ({report.calibration_name})" if report.calibrated else "纯 llm-sim（未校准）"
    lines.append(f"## {report.scenario_name} · {cal_label}")
    lines.append("")
    lines.append(
        f"- **统计范围**：`{report.scope}`（{report.op_count} 个有效算子） · "
        f"**硬件**：`{report.hardware.name}`（{report.hardware.num_aic} AIC / {report.hardware.num_aiv} AIV，"
        f"HBM {report.hardware.mem_bw_tbs:.1f} TB/s × {report.hardware.mem_bw_ratio:.2f}）"
    )
    if report.measured_refs_ms.get("va_device_ms") or report.measured_refs_ms.get("mk_device_ms"):
        va_d = report.measured_refs_ms.get("va_device_ms")
        mk_d = report.measured_refs_ms.get("mk_device_ms")
        va_s = report.measured_refs_ms.get("va_service_ms")
        mk_s = report.measured_refs_ms.get("mk_service_ms")
        ref_parts = []
        if va_d is not None:
            ref_parts.append(f"实测 VA 设备窗 `{va_d:.3f} ms`")
        if mk_d is not None:
            ref_parts.append(f"实测 MK 设备窗 `{mk_d:.3f} ms`")
        if va_s is not None:
            ref_parts.append(f"VA TPOT `{va_s:.3f} ms`")
        if mk_s is not None:
            ref_parts.append(f"MK TPOT `{mk_s:.3f} ms`")
        lines.append("- **板测参照**：" + " · ".join(ref_parts))
    lines.append(
        f"- **主瓶颈资源池**：段内调度 `{report.dominant_pool_stage}` · "
        f"全图调度 `{report.dominant_pool_global}` · 融合后 `{report.dominant_pool_fused}`"
    )
    lines.append("")

    # 1. Progressive Bounds Table
    has_va_meas = bool(report.speedups_vs_measured_va)
    has_mk_meas = bool(report.speedups_vs_measured_mk)
    header = "| 阶梯口径 | 耗时 (ms) | 相对串行基线降幅 | 相对串行加速上限 |"
    sep = "| --- | ---: | ---: | ---: |"
    if has_va_meas:
        header += " 相对实测 VA 上限 |"
        sep += " ---: |"
    if has_mk_meas:
        header += " 相对实测 MK 剩余 |"
        sep += " ---: |"
    lines.append("### 1. 启发式敏感性情景（Heuristic Scenarios，非严格物理下界）")
    lines.append("")
    lines.append(
        "> [!WARNING]\n"
        "> 下表 `A0/A1/A2/B1/B2` 含有经验假设（如 `tile_stream_overlap=0.85`、`1 - f * r_g` 均匀缩放、校准情景的 `hbm_frac` 启发式假设），"
        "**仅用于方向性敏感性分析，严禁作为严格物理下界或立项性能封顶**。严格可审计物理下界 $L_{\\mathcal{A}}$ 请见 `2026-12-10-track1-strict-bounds.md`。"
    )
    lines.append("")
    lines.append(header)
    lines.append(sep)

    rows = [
        ("`llm-sim` 原生输出 (`org_total_time`，按 `1024^4` 口径)", report.t_llmsim_org_ms, None),
        ("原生串行基线 `T_native_serial`（还原 Dispatch）", report.t_native_serial_ms, None),
        ("情景 S0 · 仅去发射间隙 `S_no_launch`（仅去 `head_time`）", report.l_no_launch_ms, "no_launch"),
        ("情景 A0 · 段内异构重叠（保留算子屏障）`S_sched_op`", report.l_sched_op_overlap_ms, "sched_op_overlap"),
        ("情景 A1 · 段内重叠 + tile 流水插值 `S_sched_stage`", report.l_sched_stage_ms, "sched_stage"),
        ("情景 A2 · 跨层全局资源池假设 `S_sched_global`", report.l_sched_global_ms, "sched_global"),
        ("情景 B1 · 段内 + 融合/合读假设 `S_fused_stage`", report.l_fused_stage_ms, "fused_stage"),
        ("情景 B2 · 跨层 + 融合/合读假设 `S_fused_global`", report.l_fused_global_ms, "fused_global"),
        ("`llm-sim` 必需负载 SI 十进制 100% 硬件峰值参考（不含实图纠偏）", report.l_hw_peak_ref_ms, "hw_peak_ref"),
    ]
    for label, ms, key in rows:
        if key is None:
            row = f"| {label} | {ms:.3f} | — | — |"
            if has_va_meas:
                row += " — |"
            if has_mk_meas:
                row += " — |"
        else:
            red = -report.reduction_pct_vs_serial[key]
            sp = _fmt_sp(report.speedups_vs_serial[key])
            row = f"| {label} | **{ms:.3f}** | {red:+.1f}% | **{sp}** |"
            if has_va_meas:
                row += f" {_fmt_sp(report.speedups_vs_measured_va.get(key))} |"
            if has_mk_meas:
                row += f" {_fmt_sp(report.speedups_vs_measured_mk.get(key))} |"
        lines.append(row)
    lines.append("")

    # 2. Resource Pool Attribution
    lines.append("### 2. 全图资源池汇总（ms）")
    lines.append("")
    lines.append("| 口径 | AIC 占核 | AIV 占核 | HBM 带宽时间 | 互联 Comm | 决定瓶颈 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    ps = report.pool_sums_sched_ms
    pf = report.pool_sums_fused_ms
    pp = report.pool_sums_peak_ms
    lines.append(
        f"| 当前算子（调度上界） | {ps['AIC']:.3f} | {ps['AIV']:.3f} | {ps['HBM']:.3f} | {ps['Comm']:.3f} | **{report.dominant_pool_global}** |"
    )
    lines.append(
        f"| 开启融合/合读开关后 | {pf['AIC']:.3f} | {pf['AIV']:.3f} | {pf['HBM']:.3f} | {pf['Comm']:.3f} | **{report.dominant_pool_fused}** |"
    )
    lines.append(
        f"| `llm-sim` SI 100% 硬件峰值（必需 HBM / 全量 HBM） | {pp['Cube_Peak']:.3f} | {pp['Vec_Peak']:.3f} | "
        f"{pp['HBM_Peak_Mandatory']:.3f} / {pp['HBM_Peak_All']:.3f} | {pp['Comm_Peak']:.3f} | "
        f"{max(('Cube_Peak', 'Vec_Peak', 'HBM_Peak_Mandatory', 'Comm_Peak'), key=lambda k: pp[k])} |"
    )
    lines.append("")

    # Fusion levers breakdown
    lev = report.fusion_lever_savings_ms
    lines.append(
        f"融合开关明细：UB 消中间激活 HBM 流量 `-{lev['ub_act_hbm_saved_ms']:.3f} ms` · "
        f"LI 共享前缀合读 `-{lev['li_shared_prefix_saved_ms']:.3f} ms` · "
        f"去首 Dispatch 偏斜 `-{lev['first_dispatch_skew_saved_ms']:.3f} ms`"
    )
    lines.append("")

    # 3. Stage Summary
    lines.append("### 3. 分阶段上界拆解（ms）")
    lines.append("")
    lines.append("| 阶段 | 段数 | 串行基线 | 去发射 | 段内调度 A1 | 融合后 B1 | AIC 池 | AIV 池 | HBM 池 | Comm 池 | A1 降幅 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for st_name, st in sorted(report.stage_summary_ms.items(), key=lambda kv: -kv[1]["serial_ms"]):
        lines.append(
            f"| `{st_name}` | {int(st['segments'])} | {st['serial_ms']:.3f} | {st['no_launch_ms']:.3f} | "
            f"**{st['sched_stage_ms']:.3f}** | **{st['fused_stage_ms']:.3f}** | "
            f"{st['aic_occ_ms']:.3f} | {st['aiv_occ_ms']:.3f} | {st['hbm_ms']:.3f} | {st['comm_occ_ms']:.3f} | "
            f"{-st['sched_saving_pct']:+.1f}% |"
        )
    lines.append("")

    # 4. Family Ablation Ceiling Table
    lines.append("### 4. 算子族归零消融上限（只优化单族最多省多少）")
    lines.append("")
    lines.append(
        "| 算子族 | 算子数 | 串行占比 | 串行耗时 (ms) | 段内归零最多省 (ms) | 占 A1 降幅上限 | 必需 HBM (有效/峰值 ms) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ab in report.family_ablations:
        lines.append(
            f"| `{ab.family}` | {ab.op_count} | {ab.serial_share_pct:.1f}% | {ab.serial_ms:.3f} | "
            f"**{ab.stage_zero_saving_ms:.3f}** | {ab.stage_zero_saving_pct:.1f}% | "
            f"{ab.mandatory_hbm_eff_ms:.3f} / {ab.mandatory_hbm_peak_ms:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_reports(
    reports: Iterable[UpperBoundReport],
    *,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> str:
    rep_list = list(reports)
    md_sections = [
        "# MegaKernel 启发式敏感性情景分析（主线 1 辅助参照 · 非严格物理下界）",
        "",
        "> 由 `simulator/mk-sim` 基于 `simulator/llm-sim` 算子模型与实测时长对齐配置生成（已按 2026-12-10 Astra 复核修正 `hc_pre` 权重分类、SI 十进制 TB/s 单位与口径降级）。",
        "> 严格可审计物理下界 $L_{\\mathcal{A}}$ 请以 `2026-12-10-track1-strict-bounds.md` 为准。",
        "",
    ]
    for r in rep_list:
        md_sections.append(format_report_markdown(r))
    md_text = "\n".join(md_sections)

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps([r.to_dict() for r in rep_list], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return md_text
