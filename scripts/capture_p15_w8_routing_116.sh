#!/usr/bin/env bash
# Strictly isolated 1-shot P1.5 W8 8-rank routing capture inside container `glm_flash53` on npu-116.
# - Clones `/tmp/infer/dspark7-116/p4-full-20261210` into `/tmp/infer/dspark7-116/p15-routing-20261211`
#   (NEVER mutates p4-full-20261210, p2-20261210, p3-20261210, or /mnt/share).
# - Applies ONLY the 3-point opt-in `groups: int64[7]` retention hook (4,200 B/rank GM, 0 extra ops/syncs inside graph.run()).
# - Runs ONE P4 Full `diag` arm dumping steps 8,12,16,20 across all 8 ranks + same-window graph_device_ms.
#
# Usage (inside npu-116 host):
#   docker exec -i glm_flash53 bash < capture_p15_w8_routing_116.sh
set -euo pipefail
umask 077

BASE="/tmp/infer/dspark7-116"
SRC_DIR="${P15_SRC_DIR:-$BASE/p4-full-20261210}"
DST_DIR="${P15_DST_DIR:-$BASE/p15-routing-20261211}"
DUMP_DIR="$DST_DIR/routing-dumps"
DUMP_STEPS="${DS7_W8_DUMP_ROUTING_STEPS:-8,12,16,20}"
PYTHON="${PYTHON_BIN:-/usr/local/python3.12.16/bin/python}"

echo "[P1.5] Checking /tmp free space and source staging dir..."
df -h /tmp "$BASE" || true
test -d "$SRC_DIR/runtime/src" || { echo "ERROR: missing $SRC_DIR/runtime/src"; exit 1; }

echo "[P1.5] Checking for active NPU/vLLM/MK worker processes before start..."
if [[ -f "$SRC_DIR/check-processes.py" ]]; then
    "$PYTHON" -B "$SRC_DIR/check-processes.py" || { echo "ERROR: active NPU processes found; aborting safely."; exit 1; }
fi

rm -rf "$DST_DIR"
mkdir -p "$DST_DIR" "$DUMP_DIR"
cp -a "$SRC_DIR/runtime" "$DST_DIR/runtime"
for f in run-arm.sh run-mode.sh runtime-env.sh check-processes.py reap.py p2.env zero-sync.env p3.env promotion.env w8-owner-opt-wave7-g1g4.plan; do
    if [[ -e "$SRC_DIR/$f" ]]; then
        cp -a "$SRC_DIR/$f" "$DST_DIR/$f"
    fi
done

echo '328b06cf860b1b4854259b887b6f08c76641efd7f33a00c7f9654064689cd07c  w8-owner-opt-wave7-g1g4.plan' | (cd "$DST_DIR" && sha256sum -c -)

echo "[P1.5] Rewriting staged paths to point strictly inside $DST_DIR..."
"$PYTHON" -B - "$SRC_DIR" "$DST_DIR" <<'PY'
import sys
from pathlib import Path

src_dir, dst_dir = sys.argv[1], sys.argv[2]
for rel in ("run-arm.sh", "run-mode.sh", "runtime-env.sh", "runtime/flags-wave8.env"):
    p = Path(dst_dir) / rel
    if p.is_file():
        txt = p.read_text(encoding="utf-8")
        if src_dir in txt:
            p.write_text(txt.replace(src_dir, dst_dir), encoding="utf-8")
            print(f"  repointed {rel}")
PY

echo "[P1.5] Patching isolated overlay with 3-point opt-in groups retention hook..."
"$PYTHON" -B - "$DST_DIR/runtime/src/examples/models/glm_5_3_flash/decode_255k/overlay" <<'PY'
import py_compile
import sys
from pathlib import Path

ov = Path(sys.argv[1])

# 1) ep8_model_moe.py: retain `groups: int64[7]` (4,200 B/rank across 75 layers, 0 extra ops)
p_moe = ov / "ep8_model_moe.py"
s_moe = p_moe.read_text(encoding="utf-8")
assert "down = self._experts(moe, rq, rs, groups)" in s_moe
if "import os\n" not in s_moe:
    s_moe = "import os\n" + s_moe
hook_moe = (
    '        if os.environ.get("DS7_W8_DUMP_ROUTING_DIR"):\n'
    '            self.capture.retain_output(groups)\n'
    '            if not hasattr(self, "_captured_groups"):\n'
    '                self._captured_groups = {}\n'
    '            self._captured_groups[slot] = groups\n'
    '        down = self._experts(moe, rq, rs, groups)'
)
s_moe = s_moe.replace("        down = self._experts(moe, rq, rs, groups)", hook_moe, 1)
p_moe.write_text(s_moe, encoding="utf-8")

# 2) glm53_bs1_window.py: expose retained `self.moe_groups` tuple on BS1WindowGraph
p_win = ov / "glm53_bs1_window.py"
s_win = p_win.read_text(encoding="utf-8")
target_win = '        if moe.next_layer != 78:\n            raise RuntimeError("W8 target did not capture every E56 routed layer through 77")'
assert target_win in s_win
hook_win = (
    target_win
    + '\n        self.moe_groups = (\n'
    + '            tuple(moe._captured_groups[s] for s in range(75))\n'
    + '            if hasattr(moe, "_captured_groups") and len(moe._captured_groups) == 75\n'
    + '            else None\n'
    + '        )'
)
s_win = s_win.replace(target_win, hook_win, 1)
p_win.write_text(s_win, encoding="utf-8")

# 3) glm53_mk_ep.py: rank-locked step counter + post-execute D2H dump on designated target steps only
p_ep = ov / "glm53_mk_ep.py"
s_ep = p_ep.read_text(encoding="utf-8")
target_agree = "                self._agree_w8_ready(warm_ready, async_launch, clock_row)"
assert target_agree in s_ep
s_ep = s_ep.replace(
    target_agree,
    target_agree + '\n                self._p15_w8_step = getattr(self, "_p15_w8_step", 0) + 1',
    1,
)
target_after_exec = '                if timing is not None:\n                    timing.mark("replay_and_outputs_enqueue")'
assert target_after_exec in s_ep
hook_ep = (
    '                _p15_dir = os.environ.get("DS7_W8_DUMP_ROUTING_DIR")\n'
    '                if _p15_dir and getattr(graph, "moe_groups", None) is not None:\n'
    '                    _p15_steps = {int(x) for x in os.environ.get("DS7_W8_DUMP_ROUTING_STEPS", "8,12,16,20").split(",") if x.strip()}\n'
    '                    if getattr(self, "_p15_w8_step", 0) in _p15_steps:\n'
    '                        import json as _p15_json\n'
    '                        torch.npu.synchronize()\n'
    '                        _ev_ms = None\n'
    '                        if timing is not None and getattr(timing, "graph_events", None) is not None:\n'
    '                            _ev_ms = float(timing.graph_events[0].elapsed_time(timing.graph_events[1]))\n'
    '                        _rec = {\n'
    '                            "rank": int(self.gate.rank),\n'
    '                            "p15_w8_step": int(self._p15_w8_step),\n'
    '                            "gate_sequence": int(self.gate.sequence),\n'
    '                            "graph_id": int(graph.graph._session.get_graph_id()),\n'
    '                            "owner": graph.owner,\n'
    '                            "request_id": None if idle else str(rid),\n'
    '                            "start_pos": int(start),\n'
    '                            "count": int(count),\n'
    '                            "graph_device_ms": _ev_ms,\n'
    '                            "groups": [g.detach().cpu().tolist() for g in graph.moe_groups],\n'
    '                        }\n'
    '                        os.makedirs(_p15_dir, exist_ok=True)\n'
    '                        _dst = os.path.join(_p15_dir, f"rank-{self.gate.rank}-step-{self._p15_w8_step}.json")\n'
    '                        _tmp = _dst + ".tmp"\n'
    '                        with open(_tmp, "w", encoding="utf-8") as _f:\n'
    '                            _p15_json.dump(_rec, _f)\n'
    '                        os.replace(_tmp, _dst)\n'
    + target_after_exec
)
s_ep = s_ep.replace(target_after_exec, hook_ep, 1)
p_ep.write_text(s_ep, encoding="utf-8")

for p in (p_moe, p_win, p_ep):
    py_compile.compile(str(p), doraise=True)
    print(f"  compiled OK: {p.name}")
PY

echo "[P1.5] Launching isolated P4 Full diag arm with DS7_W8_DUMP_ROUTING_STEPS=$DUMP_STEPS..."
cd "$DST_DIR"
export DS7_W8_DUMP_ROUTING_DIR="$DUMP_DIR"
export DS7_W8_DUMP_ROUTING_STEPS="$DUMP_STEPS"
export DS7_SOURCE="$DST_DIR/runtime/src"

cleanup() {
    echo "[P1.5] Ensuring clean worker shutdown..."
    if [[ -f "$DST_DIR/reap.py" ]]; then
        "$PYTHON" -B "$DST_DIR/reap.py" || true
    fi
}
trap cleanup EXIT

# Invoke the staged P4 Full diag runner (`run-arm.sh` or `run-mode.sh` — inspect args on host if needed)
if [[ -x "$DST_DIR/run-mode.sh" ]]; then
    bash "$DST_DIR/run-mode.sh" diag
elif [[ -x "$DST_DIR/run-arm.sh" ]]; then
    bash "$DST_DIR/run-arm.sh" diag
else
    echo "ERROR: neither run-mode.sh nor run-arm.sh executable in $DST_DIR"
    exit 1
fi

echo "[P1.5] Packing compact routing receipts..."
ls -la "$DUMP_DIR" | head -n 40
tar -czf "$DST_DIR/p15-routing-receipts.tgz" -C "$DST_DIR" routing-dumps
echo "[P1.5] DONE -> $DST_DIR/p15-routing-receipts.tgz"
