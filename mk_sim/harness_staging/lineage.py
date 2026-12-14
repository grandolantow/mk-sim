"""Content-addressed revision archive with reversible per-card edits."""
import json

from .contracts import canonical, digest, require


def inverse(parent, child):
    before = {c["id"]: c for c in parent}
    require([c["id"] for c in child if c["id"] in before] == list(before), "lost history")
    return dict(parent=digest(parent), child=digest(child),
                restore={c["id"]: before.get(c["id"]) for c in child
                         if c != before.get(c["id"])})


def rollback(child, patch):
    require(digest(child) == patch["child"], "wrong child")
    restore = patch["restore"]
    result = [restore.get(c["id"], c) for c in child if restore.get(c["id"], c)]
    require(digest(result) == patch["parent"], "rollback digest mismatch")
    return json.loads(canonical(result))


class Archive:
    def __init__(self, root):
        self._nodes = {digest(root): canonical(root)}
        self.edges = {}

    def branch(self, child, parents):
        key = digest(child)
        require(parents and key not in self._nodes, "duplicate revision")
        self.edges[key] = [inverse(self.read(parent), child) for parent in parents]
        self._nodes[key] = canonical(child)
        return key

    def read(self, key):
        return json.loads(self._nodes[key])
