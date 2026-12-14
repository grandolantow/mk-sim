import io
import json
from contextlib import redirect_stdout
from unittest import TestCase
from unittest.mock import patch

from mk_sim.harness_staging import dry_run_evolve as dry
from mk_sim.harness_staging.contracts import constitution, digest, load
from mk_sim.harness_staging.runtime_gates import GATES, runtime_gates
from mk_sim.harness_staging.runtime_projection import ENTRY, project

SYNC = "runtime_cards/synchronization.md"


class RuntimeProjection(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.legacy = dry.build()
        merged = next(v for k, v in cls.legacy.items() if "MERGED" in k)
        cls.cards = json.loads(merged["candidate.json"])
        cls.overlay = load("playbook/runtime_overlay_v0.2.json")
        cls.l0 = constitution()
        cls.views = dry.build_runtime_views()
        cls.ablation, cls.full, cls.refined = cls.views.values()

    def test_legacy_bytes(self):
        self.assertEqual(set(self.legacy), {
            "PROP-EP16-001-V0.1-ba290d2d8a92f527",
            "PROP-T4-001-V0.1-1d85b7647c83f0e2",
            "PROP-MERGED-V1-V0.1-82146719732ef58b",
        })
        for name, files in self.legacy.items():
            self.assertEqual(name[-16:], dry.sha(files["checksums.sha256"])[:16])
            for path, data in files.items():
                self.assertEqual(data, (dry.OUTPUT / name / path).read_bytes())

    def test_deterministic_seal(self):
        self.assertEqual(self.views, dry.build_runtime_views())
        for mode, (name, files) in zip(("v0.2r", "v0.2", "v0.2.1"), self.views.items()):
            self.assertEqual(dry.build_runtime_views(mode), {name: files})
            report = json.loads(files["runtime_gate_report.json"])
            self.assertTrue(all(report[key] == "PASS" for key in GATES))
            checks = "".join(f"{dry.sha(files[k])}  {k}\n" for k in sorted(files)
                             if k != "checksums.sha256").encode()
            self.assertEqual(checks, files["checksums.sha256"])
            self.assertEqual(name, f"PROP-RUNTIME-{mode.upper()}-{dry.sha(checks)[:16]}")

    def test_historical_bytes(self):
        for name in ("PROP-RUNTIME-V0.2R-f5602e8d4005ec60", "PROP-RUNTIME-V0.2-17f53dbec8a1cad8"):
            root = dry.OUTPUT / "runtime_views" / name
            self.assertEqual(self.views[name], {p.relative_to(root).as_posix(): p.read_bytes()
                                               for p in root.rglob("*") if p.is_file()})

    def test_entry_only(self):
        self.assertEqual(self.full.keys(), self.refined.keys())
        self.assertEqual({k for k in self.full if self.full[k] != self.refined[k]},
                         {ENTRY, "runtime_manifest.json", "runtime_gate_report.json", "checksums.sha256"})
        cards = [k for k in self.full if k.startswith("runtime_cards/") and k.endswith(".md")]
        self.assertEqual(len(cards), 14)
        for path in cards:
            self.assertEqual(self.full[path], self.refined[path])
        lines = self.full[ENTRY].decode().split("\n")
        lines[6] = "- 以下是自检项，无须逐项写进答复。"
        lines[10] = "- 检查结论可能何时翻转。等价性和稳定性已证、单一界限足以决策时，直接作答，不追加无关验证。"
        lines[14] = "- 只为可能改变判断的缺口查卡。简单问题默认不查，至多一张。仅当目标中另有独立机制可能改变决定时才开第二张。仅为反驳外部类比不查卡。"
        lines[16] = "- 重复误差累积、外推或择优时，检查相关误差和选择偏差。新观测前固定对照、预测、候选、端点、边际及失败处理。"
        lines[20] = "若需排期，分算墙钟与稀缺资源占用。可移出的工作离线做，依赖结束即释放资源，必要时再申请。若须连续占用，说明原因和代价。\n\n" \
                    "沿用问题里的说法，先给决定和关键数字。简单题通常一段或一张小表即可。复杂题只展开影响行动的风险、验证和回退。不照搬提纲、卡片标题或内部标签。"
        self.assertEqual(self.refined[ENTRY], "\n".join(lines).encode())
        self.assertLessEqual(len(self.refined[ENTRY]) + len(self.refined["runtime_cards/tile-waves.md"]), 5000)

    def test_refined_inactive(self):
        manifest = json.loads(self.refined["runtime_manifest.json"])
        self.assertEqual(manifest, dict(json.loads(self.full["runtime_manifest.json"]), version="V0.2.1"))
        self.assertEqual(manifest["status"], "STAGED_INACTIVE")
        self.assertEqual(manifest["EG5"], "BLOCKED_MISSING_EVIDENCE")
        self.assertEqual(manifest["promotion"], "FORBIDDEN")
        report = runtime_gates(self.refined, self.cards, self.l0, self.overlay, entry_version="v0.2.1")
        self.assertTrue(all(report[key] == "PASS" for key in GATES))
        with self.assertRaises(ValueError):
            project(self.cards, self.l0, entry_version="v0.2.1")

    def test_six_supplements_only(self):
        self.assertEqual(self.full[ENTRY], self.ablation[ENTRY])
        for files, version, overlay in [(self.ablation, "V0.2-R", None),
                                        (self.full, "V0.2", self.overlay)]:
            manifest = json.loads(files["runtime_manifest.json"])
            self.assertEqual(manifest["version"], version)
            self.assertEqual(manifest["parent_candidate_digest"], digest(self.cards))
            self.assertEqual(manifest["constitution_digest"], self.l0)
            self.assertEqual(manifest["overlay_digest"], digest(overlay) if overlay else None)
            self.assertEqual(len(manifest["cards"]), 14)
            self.assertNotIn(b"shmem_quiet", files[SYNC])
            for path, record in manifest["cards"].items():
                self.assertEqual(files[ENTRY].count(path.encode()), 1)
                self.assertEqual(files[path].count(b"\n## "), 4)
                card = next(c for c in self.cards if c["id"] == record["card_id"])
                self.assertEqual(record["source_card_digest"], digest(card))
                self.assertEqual(record["decision_authority"], card["decision_authority"])
                self.assertEqual(record["revision"], card["revision"])
                self.assertEqual(record["bytes"], len(files[path]))
                addition = self.overlay["cards"].get(card["id"])
                self.assertEqual(self.ablation[path] != self.full[path], bool(addition))
                if addition:
                    self.assertIn(addition.encode(), self.full[path])
        with self.assertRaises(ValueError):
            project(self.cards, self.l0, dict(self.overlay, parent_candidate_digest="wrong"))

    def test_white_list(self):
        cards = [dict(c, aliases=["PAT-SECRET"], extra="SHADOW") for c in self.cards]
        projected = project(cards, self.l0)
        for path in projected:
            if path.endswith(".md"):
                self.assertEqual(projected[path], self.ablation[path])

    def check_mutation(self, path, content, gate):
        files = {**self.full, path: content}
        self.assertEqual(runtime_gates(files, self.cards, self.l0, self.overlay)[gate], "FAIL")

    def test_isolation(self):
        for tag in (b"PAT-", b"SHADOW"):
            self.check_mutation(SYNC, self.full[SYNC] + tag, "RV3_isolation")
        self.check_mutation("runtime_cards/Skill.md", b"", "RV3_isolation")
        for token in (b"STAGED_INACTIVE", b"FORBIDDEN", b"BLOCKED_MISSING_EVIDENCE"):
            path = "runtime_manifest.json"
            self.check_mutation(path, self.full[path].replace(token, b"changed"), "RV3_isolation")

    def test_hygiene(self):
        for path in (ENTRY, SYNC):
            for tag in (b"shmem_quiet", b"HCCS", b"RDMA"):
                self.check_mutation(path, self.full[path] + tag, "RV5_cross_regime_hygiene")
        cards = self.overlay["cards"].copy()
        cards["PAT-CROSS-NODE-COLLECTIVE-SCALING"] += "{1, 2, 4, 8, 16, 32, 64}"
        overlay = dict(self.overlay, cards=cards)
        files = project(self.cards, self.l0, overlay)
        self.assertEqual(runtime_gates(files, self.cards, self.l0, overlay)[GATES[4]], "FAIL")

    def test_semantic_deletions(self):
        card = self.cards[0]
        path = "runtime_cards/tile-waves.md"
        for token in (card["model"]["terms"][0]["expression"],
                      card["falsification_probe"]["rejection_rule"], "（us）",
                      "仅用于解释和估算，不能据此直接定版。"):
            self.assertIn(token.encode(), self.full[path])
            self.check_mutation(path, self.full[path].replace(token.encode(), b""), GATES[1])
        path = "runtime_cards/graph-reconciliation.md"
        token = self.cards[7]["decision_procedure"]["checks"][0]["instruction"].encode()
        self.check_mutation(path, self.full[path].replace(token, b""), GATES[1])

    def test_cli(self):
        with patch.object(dry, "emit") as emit, redirect_stdout(io.StringIO()) as stdout:
            dry.main(["--dry-run", "--episode", "all", "--runtime-view", "all", "--emit-proposals"])
        self.assertEqual([call.args for call in emit.call_args_list],
                         [(dry.OUTPUT / "runtime_views" / k, v) for k, v in self.views.items()])
        for token in ["RV%d=PASS" % i for i in range(1, 6)] + [
                "EG5=BLOCKED_MISSING_EVIDENCE promotion=FORBIDDEN"]:
            self.assertEqual(stdout.getvalue().count(token), 3)
