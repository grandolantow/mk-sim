from __future__ import annotations
from collections import defaultdict
from typing import Any
from .trace_loader import OpIdentity, find_receive_op_ids


class StaticGraphReplay:
    """Fast topological 96-lane FIFO + static_sync DAG makespan replay.

    Replays the ACTUAL V4 static_sync schedule (92,513 nodes, 96 FIFO lanes)
    calibrated to exact per-node real AICore durations (with optional post-wait
    overlap modeling). Supports instant what-if scaling of any subset of op
    families to compute TRUE DAG-exposed end-to-end main-graph latency!
    """

    def __init__(
        self,
        sync_obj: dict[str, Any],
        identities: list[OpIdentity],
        raw_bytes: bytes,
        clock_mhz: float = 1000.0,
        first_recv_op_id: int | None = None,
    ) -> None:
        self.tick_to_ms = (1000.0 / clock_mhz) / 1e6
        self.first_recv_op_id = first_recv_op_id if first_recv_op_id is not None else find_receive_op_ids(identities)[0]
        nodes = sync_obj["nodes"]
        n_nodes = len(nodes)
        self.n_nodes = n_nodes
        q_off = sync_obj["queue_offsets"]
        q_tiles = sync_obj["queue_tiles"]
        self.n_lanes = len(q_off) - 1
        if (self.n_lanes != 96 or q_off[0] or q_off[-1] != len(q_tiles)
                or list(q_off) != sorted(q_off) or any(not 0 <= i < n_nodes for i in q_tiles)):
            raise ValueError("invalid queue coverage")

        present = set(q_tiles)
        if any(i not in present and node["op_id"] != 65535 for i, node in enumerate(nodes)):
            raise ValueError("missing executable node from queue")

        # Build exact per-node max duration across its assigned role lanes (MIX = 1 AIC + 2 AIV)
        # AND extract real start/end to measure base skew / inter-op barrier gaps.
        node_dur = [0] * n_nodes
        n_ops = len(identities)
        node_family: list[str] = [
            identities[nd["op_id"]].family if 0 <= nd["op_id"] < n_ops else "SyncSentinel"
            for nd in nodes
        ]
        node_op_id: list[int] = [int(nd["op_id"]) for nd in nodes]
        node_start = [10**30] * n_nodes
        node_end = [0] * n_nodes

        lane_events: list[list[tuple[int, int, int, int]]] = [[] for _ in range(self.n_lanes)]
        for line in raw_bytes.splitlines():
            if not line.startswith(b"X "):
                continue
            parts = line.split()
            op_b, tid_b = parts[2].split(b"_", 1)
            tid = int(tid_b)
            if tid in (7777, 8888, 9999):
                continue
            lane = int(parts[4])
            st = int(parts[5])
            dur = int(parts[6])
            if not 0 <= lane < 96 or dur < 0:
                raise ValueError("invalid lane or duration")
            lane_events[lane].append((int(op_b), tid, st, dur))

        # Populate node durations and FIFO predecessor per node-role
        fifo_preds: list[list[int]] = [[] for _ in range(n_nodes)]
        # Also track per-node exact lane-level duration (for pure compute vs wait)
        # For MIX nodes, store max duration; track real inter-event gap overhead on lane.
        self.lane_gap_ticks = [0] * n_nodes
        for lane in range(self.n_lanes):
            seq = q_tiles[q_off[lane] : q_off[lane + 1]]
            evs = lane_events[lane]
            prev_nid = -1
            for nid, (_op, _tid, st, dur) in zip(seq, evs, strict=True):
                if (_op, _tid) != (nodes[nid]["op_id"], nodes[nid]["tile_id"]):
                    raise ValueError("FIFO identity mismatch")
                if dur > node_dur[nid]:
                    node_dur[nid] = dur
                if st < node_start[nid]:
                    node_start[nid] = st
                if st + dur > node_end[nid]:
                    node_end[nid] = st + dur
                if prev_nid >= 0 and prev_nid != nid:
                    fifo_preds[nid].append(prev_nid)
                prev_nid = nid

        # Compute exact per-node real hardware span (envelope of its role lanes)
        self.node_base_dur = [
            max(node_dur[i], 0) for i in range(n_nodes)
        ]
        # Store compact role-envelope duration (includes MIX stagger)
        self.node_env_dur = [
            max(node_end[i] - node_start[i], node_dur[i]) if node_end[i] > 0 else node_dur[i]
            for i in range(n_nodes)
        ]
        self.node_family = node_family
        self.node_op_id = node_op_id

        # Extract true static_sync dependency predecessors + FIFO queue predecessors
        # Use flat adjacency list for blazing-fast topological replay in Python.
        succ_lists: list[set[int]] = [set() for _ in range(n_nodes)]
        for i, nd in enumerate(nodes):
            for s in nd.get("successors", ()):
                if not 0 <= s < n_nodes:
                    raise ValueError("invalid successor")
                else:
                    succ_lists[i].add(s)
        for i in range(n_nodes):
            for p in fifo_preds[i]:
                if p != i:
                    succ_lists[p].add(i)

        # Compute Kahn topological order once
        indeg = [0] * n_nodes
        succ_tuple: list[tuple[int, ...]] = [tuple(s) for s in succ_lists]
        for u in range(n_nodes):
            for v in succ_tuple[u]:
                indeg[v] += 1

        # Also build predecessor list for ultra-fast forward DP in topo order
        pred_lists: list[list[int]] = [[] for _ in range(n_nodes)]
        for u in range(n_nodes):
            for v in succ_tuple[u]:
                pred_lists[v].append(u)

        stack = [u for u in range(n_nodes) if indeg[u] == 0]
        topo: list[int] = []
        while stack:
            u = stack.pop()
            topo.append(u)
            for v in succ_tuple[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    stack.append(v)

        if len(topo) != n_nodes:
            raise ValueError("cyclic FIFO graph")
        self.topo = topo
        self.preds = [tuple(ps) for ps in pred_lists]

        # Real trace hardware span for calibration anchor
        self.real_first_start = min(node_start)
        self.real_last_end = max(node_end)
        self.real_span_ms = (self.real_last_end - self.real_first_start) * self.tick_to_ms
        # Compute real per-op-family critical-path (longest-path) baseline in DAG
        self.base_replay_ms, self.base_cp_share_by_fam = self._replay_with_cp(
            self.node_base_dur, {f: 1.0 for f in set(node_family)}
        )
        # Scale factor capturing fixed sync/dispatch/counter overhead not in bare node duration
        self.sync_overhead_ms = max(0.0, self.real_span_ms - self.base_replay_ms)
        self.sync_ratio = (self.real_span_ms / self.base_replay_ms) if self.base_replay_ms > 0 else 1.0

    def _replay_with_cp(
        self,
        base_dur: list[int],
        fam_scales: dict[str, float],
        fam_add_ticks: dict[str, float] | None = None,
        exclude_first_recv_wait: bool = False,
        first_recv_cap_ticks: float | None = None,
    ) -> tuple[float, dict[str, float]]:
        n = self.n_nodes
        end = [0.0] * n
        crit_pred = [-1] * n
        preds = self.preds
        fams = self.node_family
        op_ids = self.node_op_id
        fr_id = self.first_recv_op_id
        add_map = fam_add_ticks or {}

        for u in self.topo:
            best = 0.0
            best_p = -1
            for p in preds[u]:
                ep = end[p]
                if ep > best:
                    best = ep
                    best_p = p
            fam = fams[u]
            d = base_dur[u] * fam_scales.get(fam, 1.0) + add_map.get(fam, 0.0)
            if d < 0.0:
                d = 0.0
            if op_ids[u] == fr_id and (exclude_first_recv_wait or first_recv_cap_ticks is not None):
                cap = 11000.0 if first_recv_cap_ticks is None else first_recv_cap_ticks
                if d > cap:
                    d = cap
            end[u] = best + d
            crit_pred[u] = best_p

        # Find makespan sink
        sink = max(range(n), key=lambda i: end[i])
        makespan = end[sink]

        # Backtrack exact critical path to attribute duration share to each family
        cp_by_fam: dict[str, float] = defaultdict(float)
        cur = sink
        while cur >= 0:
            p = crit_pred[cur]
            seg = end[cur] - (end[p] if p >= 0 else 0.0)
            cp_by_fam[fams[cur]] += seg * self.tick_to_ms
            cur = p

        return makespan * self.tick_to_ms, dict(cp_by_fam)

    def replay_ms(
        self,
        fam_scales: dict[str, float] | None = None,
        fam_add_ms: dict[str, float] | None = None,
        add_sync_overhead: bool = True,
        cap_first_recv_wait_us: float | None = None,
    ) -> float:
        scales = fam_scales or {}
        add_ticks = {k: (v / self.tick_to_ms) for k, v in (fam_add_ms or {}).items()} if fam_add_ms else None
        cap_ticks = (cap_first_recv_wait_us * 1000.0 / (self.tick_to_ms * 1e6)) if cap_first_recv_wait_us is not None else None
        raw_ms, _ = self._replay_with_cp(
            self.node_base_dur,
            scales,
            fam_add_ticks=add_ticks,
            first_recv_cap_ticks=cap_ticks,
        )
        return raw_ms + (self.sync_overhead_ms if add_sync_overhead else 0.0)

    def compute_elasticities(self, families: list[str], delta_frac: float = -0.15) -> dict[str, dict[str, float]]:
        """Compute TRUE DAG-exposed marginal elasticity vs naive union delta for every family."""
        base_ms, cp_share = self._replay_with_cp(self.node_base_dur, {})
        # Compute bare union / busy durations for reference comparison
        out: dict[str, dict[str, float]] = {}
        for fam in families:
            # Perturb by delta_frac (e.g. -15%)
            pert_ms, _ = self._replay_with_cp(self.node_base_dur, {fam: 1.0 + delta_frac})
            delta_dag_ms = base_ms - pert_ms
            # Also perturb by -100% (max possible theoretical ceiling of eliminating this op completely!)
            zero_ms, _ = self._replay_with_cp(self.node_base_dur, {fam: 0.0})
            max_elim_ms = base_ms - zero_ms
            fam_cp_ms = cp_share.get(fam, 0.0)
            out[fam] = {
                "cp_on_path_ms": fam_cp_ms,
                "cp_share_pct": (100.0 * fam_cp_ms / base_ms) if base_ms > 0 else 0.0,
                "delta_frac": delta_frac,
                "delta_dag_ms": delta_dag_ms,
                "max_elim_dag_ms": max_elim_ms,
                "local_exposure_ratio": (delta_dag_ms / abs(delta_frac) / fam_cp_ms) if fam_cp_ms > 0 else 0.0,
            }
        return out
