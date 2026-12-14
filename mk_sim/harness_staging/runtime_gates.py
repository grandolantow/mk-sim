"""Offline checks on the actual projected bytes, before sealing."""
import json
import re
from itertools import combinations
from statistics import median

from .retrieval import cjk_aware_token_estimate
from .runtime_projection import AUTHORITY, ENTRY, LOCAL, RETEST, ROUTES, project

BANNED = """PAT- EPI- PHY- REF- SHADOW PROPOSED HYPOTHESIS INFORM REQUEST_CHECK
RECOMMEND DEFAULT STAGED_INACTIVE HARNESS_POLICY max_cards_per_task canaries
review_threshold dedicated_skill_validation ABSTAIN_CAUSAL REVALIDATION_REQUIRED
candidate.json regime_map constitution.json""".casefold().split()
DISCOVERY = {"skill.md", "agents.md", "gemini.md", "plugin.json", "hooks.json"}
FIXED_SLICES = re.compile(r"(?<!\d)" + r"[\s,，、]+".join(
    str(2 ** power) for power in range(7)) + r"(?!\d)")
GATES = ("RV1_determinism", "RV2_semantic_fidelity", "RV3_isolation",
         "RV4_budget", "RV5_cross_regime_hygiene")


def faithful(card, page):
    model, sep, validation = page.partition("## 最小验证与使用边界")
    if not sep:
        return False
    for term in card["model"]["terms"]:
        if f"{term['expression']}`（{term['unit']}）" not in model:
            return False
    for name, var in card["model"]["variables"].items():
        if f"`{name}`（{var['unit']}）{var['source']}" not in model:
            return False
    if any(c["instruction"] not in model for c in card["decision_procedure"]["checks"]):
        return False
    probe = card["falsification_probe"]
    required = [probe["intervention"], *probe["controlled_vars"], probe["observable"],
                probe["rejection_rule"], AUTHORITY[card["decision_authority"]], LOCAL]
    return (all(item in validation for item in required)
            and (RETEST in validation) == bool(card.get("validity_dependencies")))


def budget(pages):
    def size(text):
        return len(text.encode()), cjk_aware_token_estimate(text)

    def summary(values):
        return dict(min=min(values), median=median(values), max=max(values))

    entry = size(pages.get(ENTRY, ""))
    sizes = [size(text) for path, text in pages.items() if path.startswith("runtime_cards/")]
    if len(sizes) != 14 or not entry[0]:
        return False, {}
    stats = {"entry": dict(bytes=entry[0], estimated_tokens=entry[1]),
             "cards": dict(bytes=summary([b for b, _ in sizes]),
                           estimated_tokens=summary([t for _, t in sizes]))}
    # Each page ends with a newline, so token counts add across page boundaries.
    for n in (1, 2, 3):
        totals = [(entry[0] + sum(b for b, _ in group), entry[1] + sum(t for _, t in group))
                  for group in combinations(sizes, n)]
        stats[str(n)] = dict(count=len(totals), bytes=summary([b for b, _ in totals]),
                             estimated_tokens=summary([t for _, t in totals]))
    passed = (entry[0] <= 4096 and entry[1] <= 1400 and stats["cards"]["bytes"]["max"] <= 2600
              and stats["1"]["bytes"]["max"] <= 6500 and stats["2"]["bytes"]["max"] <= 9000
              and stats["2"]["bytes"]["median"] <= 7000 and stats["2"]["estimated_tokens"]["max"] <= 3000
              and stats["3"]["bytes"]["max"] <= 11500 and stats["3"]["estimated_tokens"]["max"] <= 4096)
    return passed, stats


def runtime_gates(files, cards, constitution_digest, overlay=None, *, entry_version="v0.2"):
    expected = project(cards, constitution_digest, overlay, entry_version=entry_version)
    actual = {k: v for k, v in files.items() if k not in ("checksums.sha256", "runtime_gate_report.json")}
    pages = {k: v.decode() for k, v in actual.items() if k.lower().endswith(".md")}
    manifest = json.loads(actual.get("runtime_manifest.json", b"{}"))
    complete = True
    for card in cards:
        path = f"runtime_cards/{ROUTES[card['id']][0]}.md"
        if (path not in pages.get(ENTRY, "") or not faithful(card, pages.get(path, ""))
                or actual.get(path) != expected[path]):
            complete = False
    isolated = (actual.keys() == expected.keys()
                and all(part.casefold() not in DISCOVERY for path in files
                        for part in path.replace("\\", "/").split("/"))
                and not any(tag in page.casefold() for page in pages.values() for tag in BANNED)
                and manifest.get("status") == "STAGED_INACTIVE"
                and manifest.get("promotion") == "FORBIDDEN"
                and manifest.get("EG5") == "BLOCKED_MISSING_EVIDENCE"
                and actual.get("runtime_manifest.json") == expected["runtime_manifest.json"])
    within, stats = budget(pages)
    clean = (all(path in pages and not re.search("shmem_quiet|HCCS|RDMA", pages[path], re.I)
                 for path in (ENTRY, "runtime_cards/synchronization.md"))
             and not any("shmem_quiet" in page.casefold() for path, page in pages.items()
                         if path != "runtime_cards/collective.md")
             and not FIXED_SLICES.search(json.dumps(overlay, ensure_ascii=False))
             and not FIXED_SLICES.search(pages.get("runtime_cards/collective.md", "")))
    outcomes = (actual == expected, complete, isolated, within, clean)
    return {**{k: "PASS" if ok else "FAIL" for k, ok in zip(GATES, outcomes)}, "budget": stats}
