"""Run all available standalone unification suites without PYTHONPATH or user site packages."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SUITES = (
    "mk_sim.micro_roofline.test_micro_roofline",
    "tests.test_route2_joint_search_v2",
    "tests.test_ep16_bs4",
    "tests.test_replay",
    "tests.test_probes",
    "tests.test_glm53_flash_m32",
    "tests.test_experience",
    "tests.test_sim_cli",
    "tests.test_sim_unification_ci",
)


def check():
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT):
        raise SystemExit("Expected a clean checkout")


if __name__ == "__main__":
    check()
    suites = [name for name in SUITES if (ROOT / name.replace(".", "/")).with_suffix(".py").is_file()]
    if (ROOT / "benchmarks/glm53_flash_m32").exists() and len(suites) != len(SUITES):
        raise SystemExit("Incomplete integration checkout")
    subprocess.run([sys.executable, "-I", "-B", "-c",
                    "import sys; sys.path.insert(0, '.'); import unittest; unittest.main(module=None)",
                    *suites], cwd=ROOT, check=True)
    check()
