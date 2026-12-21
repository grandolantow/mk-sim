"""Offline fixtures by default. Archive verification requires an explicit root."""
from pathlib import Path


def _find_workspace_root(root=None):
    if root is not None:
        candidates = [Path(root).resolve()]
    else:
        candidates = Path(__file__).resolve().parents
    for candidate in candidates:
        if (candidate / "dev_docs/megakernel-performance-model/sim_vs_real_archive").is_dir():
            return candidate
    raise FileNotFoundError("No evidence archive under the supplied root")
