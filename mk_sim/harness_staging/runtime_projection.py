"""Read-only Markdown projection of the validated merged candidate."""
import json

from .contracts import digest, require
from .retrieval import cjk_aware_token_estimate

ENTRY = "DRAFT_SKILL_INACTIVE.md"
INTRO = """# 性能建模草案（仅供离线阅读，未激活）

先独立判断，再按需查阅。以下内容只提供分析方法，不自动执行实验。

## 先算，再查

- 先回答当前该做什么、暂缓什么，以及什么证据会改变决定。
- 用现有数字算出最影响决定的量级、物理边界或盈亏临界点。标明单位、分母、端点和成立条件。缺数据就保留未知，不编参数。
- 核对工作负载与测量口径、真实架构与异构路径、改动的语义等价性。优先追问那些会改变结论的问题。
- 不引入未经证实的通信机制。跨层外推前，先核对结构同构性与共享误差来源。
- 主动提出一个可能推翻当前判断的解释。

## 按需补充

- 根据物理条件查下方索引，通常展开零至两张卡。不适用就跳过。关键条件未知时，给出最有区分力的观测。
- 只对实际涉及的机制建模。局部收益检查关键路径与共享资源，等待只计一次。拟合前核对结构和可辨识性。
- 涉及重复、搜索或外推时，检查相关误差和选择偏差。新观测前固定对照、预测、候选、端点、边际及失败处理。

## 给工程师的答复

先给结论和关键数字，再给最大风险、最小验证与回退条件。按真实预算安排工作，区分必须做和可选做。仅保留影响决定的推导。不要复述内部流程或卡片标签。

## 按需查阅索引

| 当前问题 | 适用条件 | 展开文件 |
|---|---|---|
"""

INTRO_V021 = (
    INTRO
    .replace("- 先回答当前该做什么、暂缓什么，以及什么证据会改变决定。",
             "- 以下是自检项，无须逐项写进答复。")
    .replace("- 主动提出一个可能推翻当前判断的解释。",
             "- 检查结论可能何时翻转。等价性和稳定性已证、单一界限足以决策时，直接作答，不追加无关验证。")
    .replace("- 根据物理条件查下方索引，通常展开零至两张卡。不适用就跳过。关键条件未知时，给出最有区分力的观测。",
             "- 只为可能改变判断的缺口查卡。简单问题默认不查，至多一张。仅当目标中另有独立机制可能改变决定时才开第二张。仅为反驳外部类比不查卡。")
    .replace("- 涉及重复、搜索或外推时，检查相关误差和选择偏差。新观测前固定对照、预测、候选、端点、边际及失败处理。",
             "- 重复误差累积、外推或择优时，检查相关误差和选择偏差。新观测前固定对照、预测、候选、端点、边际及失败处理。")
    .replace("先给结论和关键数字，再给最大风险、最小验证与回退条件。按真实预算安排工作，区分必须做和可选做。仅保留影响决定的推导。不要复述内部流程或卡片标签。",
             "若需排期，分算墙钟与稀缺资源占用。可移出的工作离线做，依赖结束即释放资源，必要时再申请。若须连续占用，说明原因和代价。\n\n"
             "沿用问题里的说法，先给决定和关键数字。简单题通常一段或一张小表即可。复杂题只展开影响行动的风险、验证和回退。不照搬提纲、卡片标题或内部标签。")
)

ROUTES = {
    "PAT-LINEAR-STRIPING": ("tile-waves", "切小块能省时吗", "独立工作核"),
    "PAT-SHARED-BUS-SATURATION": ("shared-bandwidth", "搬运下界多大", "共享接口饱和"),
    "PAT-L2-WORKING-SET-TRANSITION": ("cache-residency", "复用前会驱逐吗", "缓存承压"),
    "PAT-SRAM-CLIFF-LAYOUT": ("sram-cliff", "流水何时退化", "片上布局敏感"),
    "PAT-CRITICAL-PATH-EXPOSURE": ("critical-path", "局部收益能露出吗", "路径重叠"),
    "PAT-CORRELATED-REPEAT-BIAS": ("repeat-error", "误差如何累积", "重复执行"),
    "PAT-SYNCHRONIZATION-FANOUT": ("synchronization", "实际唤醒几次", "通知扇出"),
    "PAT-STRUCTURE-BEFORE-CALIBRATION": ("graph-reconciliation", "误差是否抵消", "代理图对账"),
    "PAT-DYNAMIC-WORKLOAD-MIXTURE": ("routing-mixture", "哪张卡拖尾", "路由动态变化"),
    "PAT-PURE-BODY-ISOMORPHISM": ("pure-body", "微测能回代吗", "主体同构"),
    "PAT-IDENTIFIABILITY-PROXY-GUARD": ("identifiability", "能分离机制吗", "参数混杂"),
    "PAT-HYBRID-SILICON-TOPO-SIM-COMB": ("anchored-replay", "如何分配实验", "真机与仿真结合"),
    "PAT-CROSS-NODE-COLLECTIVE-SCALING": ("collective", "握手还是排队", "跨机集合通信"),
    "PAT-SEARCH-INDUCED-RANKING-RISK": ("ranking", "胜者能复现吗", "多候选搜索"),
}
PATCHED = {"critical-path", "repeat-error", "synchronization", "anchored-replay",
           "collective", "ranking"}
CONDITIONS = {
    "independent_service": "服务独立",
    "invariant_coordination_overhead": "协同开销不变",
    "nonbinding_shared_capacity": "共享容量有余量",
    "tile_efficiency_verified": "已核实 tile 效率",
    "cross_node_collective": "跨机集合通信",
    "shared_bus_saturated": "共享总线饱和",
    "cache_pressure": "缓存承压",
    "streaming": "流式访问",
    "layout_sensitive": "性能对布局敏感",
    "overlap": "路径重叠",
    "repeated": "重复执行",
    "fanout": "通知扇出",
    "proxy_graph": "使用代理图",
    "dynamic_mixture": "工作负载动态混合",
    "matched_body": "微测与目标主体同构",
    "wrapper_overlap": "封装与主体重叠",
    "confounded": "多种机制混杂",
    "hybrid": "真机与仿真联合评估",
    "search": "从多个候选中搜索",
}
AUTHORITY = {
    "INFORM": "仅用于解释和估算，不能据此直接定版。",
    "REQUEST_CHECK": "完成上述检查前，不作定量决策。",
}
RETEST = "原标定或运行条件变化时，暂停沿用原参数并重验。"
LOCAL = "仅支持当前局部判断，整图收益需独立配对验证并保留回退。"


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def scope(regime):
    def describe(group, joiner):
        require(all(v is True for v in group.values()), "unknown regime predicate")
        return joiner.join(CONDITIONS[key] for key in group)

    text = "适用条件为" + describe(regime["require_all"], "且") + "。"
    if regime["exclude_any"]:
        text += "排除" + describe(regime["exclude_any"], "或") + "。"
    return text + regime["boundary"]


def render_card(card, addition):
    model = card["model"]
    probe = card["falsification_probe"]
    checks = [item["instruction"] for item in card["decision_procedure"]["checks"]]
    alternatives = [s.replace("shmem_quiet 尾延迟", "完成操作的尾延迟")
                    for s in card["alternatives"]]
    rules = AUTHORITY[card["decision_authority"]]
    if card.get("validity_dependencies"):
        rules += RETEST
    lines = [f"# {card['title_zh']}：{card['question']}", "", "## 适用与排除", "",
             scope(card["regime"]), "", "## 核心判断与模型", ""]
    if addition:
        lines.extend([addition, ""])
    lines.append("。".join(card["decomposition"]) + "。")
    for assumption in model["assumptions"]:
        if assumption not in card["regime"]["boundary"]:
            lines.append(assumption.rstrip("。") + "。")
    if model["terms"]:
        lines.append("")
    for term in model["terms"]:
        lines.append(f"- `{term['name']} = {term['expression']}`（{term['unit']}），{term['semantics']}。")
    if model["variables"]:
        lines.extend(["", "变量来源", ""])
        for key, var in model["variables"].items():
            lines.append(f"- `{key}`（{var['unit']}）{var['source']}。")
    if checks:
        lines.extend(["", "逐项检查以下内容。" + "、".join(checks) + "。"])
    lines.extend(["", "## 竞争解释", "", "或".join(alternatives) + "。",
                  "", "## 最小验证与使用边界", "",
                  f"控制{'、'.join(probe['controlled_vars'])}，{probe['intervention']}。"
                  f"观察{probe['observable']}，预期{probe['discriminating_outcome']}。"
                  f"拒绝规则为“{probe['rejection_rule']}”。", "", rules + LOCAL, ""])
    return "\n".join(lines).encode()


def project(cards, constitution_digest, overlay=None, *, entry_version="v0.2"):
    require(entry_version in ("v0.2r", "v0.2", "v0.2.1"), "unknown entry version")
    if entry_version == "v0.2.1":
        require(overlay is not None, "V0.2.1 requires the V0.2 overlay")
    if entry_version == "v0.2r":
        require(overlay is None, "V0.2-R excludes the overlay")
    parent = digest(cards)
    require(len(cards) == len(ROUTES) and {c["id"] for c in cards} == ROUTES.keys(),
            "expected the merged card set")
    patches = {}
    if overlay is not None:
        require(overlay.get("parent_candidate_digest") == parent, "overlay parent mismatch")
        patches = overlay.get("cards", {})
        require(patches.keys() == {k for k, (slug, *_) in ROUTES.items() if slug in PATCHED}
                and all(isinstance(s, str) and s.strip() for s in patches.values()),
                "expected six physical supplements")
    index = INTRO_V021 if entry_version == "v0.2.1" else INTRO
    files, mapping = {}, {}
    for card in cards:
        key = card["id"]
        slug, question, condition = ROUTES[key]
        path = f"runtime_cards/{slug}.md"
        index += f"|{question}|{condition}|[{slug}]({path})|\n"
        files[path] = content = render_card(card, patches.get(key))
        mapping[path] = dict(card_id=key, revision=card["revision"], source_card_digest=digest(card),
                             decision_authority=card["decision_authority"], bytes=len(content),
                             estimated_tokens=cjk_aware_token_estimate(content.decode()))
    files[ENTRY] = index.encode()
    files["runtime_manifest.json"] = json_bytes(dict(
        version=entry_version.upper() if patches else "V0.2-R", parent_candidate_digest=parent,
        overlay_digest=digest(overlay) if patches else None, constitution_digest=constitution_digest,
        status="STAGED_INACTIVE", promotion="FORBIDDEN", EG5="BLOCKED_MISSING_EVIDENCE",
        cards=mapping))
    return files
