"""Explicit offline proposal builder. No activation entry point."""
import argparse
import hashlib
import json
import stat
from pathlib import Path

from . import ENABLED, STATUS
from .contracts import ROOT, constitution, digest, load, policy, require
from .deltas import curate, merge
from .evidence import replay
from .fixture_wheel import CASES
from .gates import gates
from .hypotheses import RecordedReasoningProvider
from .lineage import Archive, inverse

OUTPUT = ROOT / "proposals"
RUNTIME_VERSIONS = ("v0.2r", "v0.2", "v0.2.1")
HISTORICAL_DIGESTS = {
    "v0.2r": "f5602e8d4005ec60a864a5c107d3addc690c27e16cbbc6bd0bcad394e7d035b6",
    "v0.2": "17f53dbec8a1cad82b3b9e002abafd569a62154bdd458aa70478675518bfd62a",
}
LABELS = {"ep16": "EP16-001", "t4": "T4-001", "all": "MERGED-V1"}
FILES = {"ep16": "cross_node_collective", "t4": "search_induced_ranking_risk"}


def safe_path(path):
    path = Path(path)
    require(path.is_relative_to(OUTPUT) and ".." not in path.parts, "outside proposals")
    for part in [path, *path.parents]:
        if part == ROOT.parent:
            break
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(info.st_mode) and not (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
            "link or junction")
    require(path.resolve().is_relative_to(OUTPUT.absolute()), "escaped output")
    return path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bundle(label, base, candidate, branches, episodes, edges):
    report = gates(base, candidate, list(branches.values()), episodes)
    misses = [case for case, axes in report["details"]["scores"].items() if not all(axes.values())]
    payload = {"version.json": {"version": "V0.1", "status": STATUS, "promotion": "FORBIDDEN"},
               "gate_report.json": report, "episodes.json": episodes,
               "delta.json": branches, "candidate.json": candidate,
               "evidence_registry.json": load("playbook/evidence_registry.json"),
               "prospective_registry.json": load("playbook/prospective_registry.json"),
               "counterexamples.json": load("playbook/counterexamples.json"),
               "inverse.json": inverse(base, candidate),
               "lineage.json": dict(base=digest(base), candidate=digest(candidate),
                                    parents=edges, constitution=constitution(),
                                    policy=digest(policy()), status=STATUS),
               "cards/hybrid_revision.json": candidate[11]}
    if candidate[0] != base[0]:
        payload["cards/linear_striping.json"] = candidate[0]
    summary = " · ".join(f"EG{i} {report[f'EG{i}']}" for i in range(1, 5))
    review = [f"# [STAGED_INACTIVE / 先不生效] V0.1 · {LABELS[label]} 人工审查",
              f"共 {len(candidate)} 张卡。{summary}。",
              "EG1–EG4 只检查开发期结构、历史回放和公开迁移样例。"
              + ("未通过全部五项检查的样例为 " + "、".join(misses) if misses
                 else "两组历史回放和八个迁移样例均通过五项行为检查") + "。",
              "**EG5 BLOCKED_MISSING_EVIDENCE**。没有真实前瞻票据。局部探针只能支持局部建议，"
              "整图盲测还需业务搭载的独立配对。禁止晋级。",
              "## 建议复核的改动"]
    for case, branch in branches.items():
        card = branch["operations"][0]["value"]
        payload[f"cards/{FILES[case]}.json"] = card
        episode = next(e for e in episodes if e["episode"] == case)
        probe = card["falsification_probe"]
        pred, obs = episode["prediction"], episode["observation"]
        prior = pred["supplied_historical_prior"]
        review.extend([f"### {card['title_zh']} · `{card['id']}`",
                       f"历史先验预测 {prior['contrast']} {'大于' if prior['predicted_sign'] > 0 else '小于'}零，观测方向相反。"
                       f"基底独立输出为 {pred['v0_playbook_decision']['action']}。"])
        if case == "ep16":
            review.extend([f"整体差值 {obs['overall_delta_us']:+} us，main_graph "
                           f"{obs['main_graph_delta_us']:+} us。两者不能合并归因，握手与争用仍未分离。",
                           "PAT-LINEAR-STRIPING 升至 revision 2。独立服务、共享容量余量、协同开销不变和 "
                           "tile 效率必须全部有证据。跨机另查协议。合成输入只演示方向。",
                           "`ceil(tiles / workers) * (startup + body_per_tile)`"])
        else:
            times = obs["delta_us"]
            review.append(f"T4-Small {times['T4-Small']:+.2f} us，T4-Best {times['T4-Best']:+.2f} us。"
                          f"相对前驱 {episode['reflection']['observed_contrast_us']:+.2f} us。"
                          "该值只表示有符号差值，未证明前驱全局最优。")
        review.extend(["候选表达式 " + ", ".join(f"`{t['expression']}`" for t in card["model"]["terms"]),
                       "还需排查 " + "、".join(card["alternatives"]) + "。",
                       f"下一步{probe['intervention']}。若{probe['rejection_rule']}，撤回假设。",
                       "混合策略补充条件为“" + branch["operations"][1]["value"] + "”"])
    if len(branches) > 1:
        review.append("三方合并保留两条独立补充条件，混合策略只增加一个版本。")
    review.append("用 inverse.json 回到 V0.1 基底。直接父节点的逆操作见 lineage.json，逐例得分见 gate_report.json。")
    files = {name: (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
             for name, value in payload.items()}
    files["REVIEW.md"] = ("\n\n".join(line for line in review if line) + "\n").encode()
    files["checksums.sha256"] = "".join(
        f"{sha(files[name])}  {name}\n" for name in sorted(files)).encode()
    return "PROP-" + LABELS[label] + "-V0.1-" + sha(files["checksums.sha256"])[:16], files


def build(which="all"):
    require(which in LABELS, "unknown episode")
    cfg = policy()
    require(ENABLED is False and cfg["enabled"] is False and cfg["status"] == STATUS
            and cfg["allowed_output_root"] == "proposals" and cfg["promotion"] == "FORBIDDEN",
            "inactive policy required")
    root = load("playbook/lineage.jsonl")
    require(digest(load("playbook/counterexamples.json")) == root["counterexamples"],
            "counterexample ledger changed")
    require(constitution() == root["constitution"], "wrong L0")
    base = load("playbook/modeling_patterns.json")
    require(digest(base) == root["digest"], "wrong V0")
    archive = Archive(base)
    episodes = [replay(k, base, RecordedReasoningProvider()) for k in CASES]
    branches = {}
    for episode in episodes:
        delta = curate(episode, base)
        if delta["operations"]:
            branches[episode["episode"]] = delta
    parents, results = [], {}
    for key, delta in branches.items():
        child = merge(base, delta)
        node = archive.branch(child, [digest(base)])
        parents.append(node)
        if which in ("all", key):
            name, files = bundle(key, base, child, {key: delta}, episodes, archive.edges[node])
            results[name] = files
    if which == "all" and len(branches) == len(CASES):
        child = merge(base, *branches.values())
        require(len(child) == 14, "missing merged cards")
        node = archive.branch(child, parents)
        name, files = bundle(which, base, child, branches, episodes, archive.edges[node])
        results[name] = files
    return results


def build_runtime_views(mode="all"):
    from .runtime_gates import GATES, runtime_gates
    from .runtime_projection import json_bytes, project

    require(mode in ("all", *RUNTIME_VERSIONS), "unknown runtime view")
    merged = [files for name, files in build("all").items() if name.startswith("PROP-MERGED-V1-")]
    require(len(merged) == 1, "missing merged proposal")
    report = json.loads(merged[0]["gate_report.json"])
    require(all(report[f"EG{i}"] == "PASS" for i in range(1, 5))
            and report["EG5"] == "BLOCKED_MISSING_EVIDENCE"
            and report["promotion"] == "FORBIDDEN", "unexpected merged gate state")
    cards = json.loads(merged[0]["candidate.json"])
    l0 = constitution()
    results = {}
    for version in RUNTIME_VERSIONS:
        if mode not in ("all", version):
            continue
        overlay = None if version == "v0.2r" else load("playbook/runtime_overlay_v0.2.json")
        files = project(cards, l0, overlay, entry_version=version)
        checks = runtime_gates(files, cards, l0, overlay, entry_version=version)
        failed = [key for key in GATES if checks[key] != "PASS"]
        require(not failed, "runtime gates failed: " + ", ".join(failed))
        files["runtime_gate_report.json"] = json_bytes(checks)
        files["checksums.sha256"] = "".join(
            f"{sha(files[name])}  {name}\n" for name in sorted(files)).encode()
        checksum = sha(files["checksums.sha256"])
        if version in HISTORICAL_DIGESTS:
            require(checksum == HISTORICAL_DIGESTS[version], f"{version} historical digest changed")
        results[f"PROP-RUNTIME-{version.upper()}-{checksum[:16]}"] = files
    return results


def emit(directory, files):
    safe_path(directory)
    for name, content in files.items():
        path = safe_path(directory / name)
        if path.exists():
            require(path.is_file() and path.read_bytes() == content, "bundle collision")
    for name, content in files.items():
        path = safe_path(directory / name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not safe_path(path).exists():
            with path.open("xb") as out:
                out.write(content)
        require(path.read_bytes() == content, "write mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--episode", choices=[*CASES, "all"], default="all")
    parser.add_argument("--emit-proposals", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--wheel", choices=["fixture"], default="fixture")
    parser.add_argument("--runtime-view", choices=["none", *RUNTIME_VERSIONS, "all"], default="none")
    args = parser.parse_args(argv)
    try:
        output = safe_path(args.output_root if args.output_root.is_absolute()
                           else ROOT / args.output_root)
        require(output == OUTPUT, "use proposals root only")
        if args.runtime_view != "none":
            from .runtime_gates import GATES

            for name, files in build_runtime_views(args.runtime_view).items():
                if args.emit_proposals:
                    emit(output / "runtime_views" / name, files)
                report = json.loads(files["runtime_gate_report.json"])
                print(name, *(f"{k[:3]}={report[k]}" for k in GATES),
                      "EG5=BLOCKED_MISSING_EVIDENCE promotion=FORBIDDEN")
            return
        results = build(args.episode)
        if not results:
            print("NO_FALSIFICATION_DELTA promotion=FORBIDDEN")
        for name, files in results.items():
            if args.emit_proposals:
                emit(output / name, files)
            report = json.loads(files["gate_report.json"])
            print(name, *(f"EG{i}={report[f'EG{i}']}" for i in range(1, 6)), "promotion=FORBIDDEN")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
