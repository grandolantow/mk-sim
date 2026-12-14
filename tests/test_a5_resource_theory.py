from __future__ import annotations

import copy
import inspect
import json
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mk_sim import a5_resource_theory as a5
from mk_sim import theoretical_bounds as legacy
from run_a5_theory_v6 import ROUTES, build_export, render_report, serialize


def dependency(left, right, tier='A_semantic', kind='TRUE_DATA'):
    return a5.DependencyEdge(left, right, kind, tier, left, right, 'synthetic proven dataflow')


def weight(amount, allocation='W'):
    return a5.ResourceDemand(0, 0, 1, 'synthetic', 'HBM', amount, 'B', 'MANDATORY_HBM_READ',
                             'A_semantic', allocation, 'fixed cold weight', 'synthetic source', True)


class TestA5ResourceTheoryV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = build_export()
        cls.hardware = cls.result['hardware']
        cls.inventory = cls.result['inventory']
        cls.proof = cls.result['theory']
        cls.rates = cls.hardware['rates']
        cls.trusted = legacy.load_p15_capture_evidence(ROUTES)['by_step'][8]
        cls.v1 = json.loads((ROUTES / 'w8_routing_receipt_step8.json').read_bytes())
        cls.v2 = {**cls.trusted, **cls.v1, 'schema_version': 'w8_routing_receipt_v2',
                  'same_window_observation': {**cls.v1['same_window_observation'], 'endpoint': a5.GRAPH_ENDPOINT}}

    def test_a5_device_inventory(self):
        self.assertEqual(set(self.hardware['devices']), set(range(8)))
        for row in self.hardware['devices'].values():
            self.assertEqual([row[k] for k in ('ai_core_num', 'aiv_num', 'aic_frequency', 'aiv_frequency')], [32, 64, 1650, 1650])

    def test_a5_ub_capacity(self):
        ub = self.hardware['sram_bytes']['UB']
        self.assertEqual(ub, 262144)
        buf = a5.SRAMBuffer('W13 K1', 204288, 0, 1)
        self.assertEqual(a5.validate_sram_liveness([buf], ub)['peak_live_bytes'], 204288)
        with self.assertRaises(ValueError):
            a5.validate_sram_liveness([buf], ub, reserved=64 * 1024)

    def test_p9b_graph_inventory(self):
        self.assertEqual([self.inventory[k] for k in ('op_count', 'tile_count', 'node_count')], [2452, 62550, 64743])
        self.assertGreater(self.inventory['native_dependency_structure']['edge_counts']['native_successors'], 62550)
        self.assertEqual(len(set(self.inventory['origin_evidence'])), 8)

    def test_p9b_mix_mapping(self):
        for row in self.inventory['ranks'].values():
            self.assertEqual([row[k] for k in ('AIC', 'AIV', 'MIX', 'occurrences', 'mix_pairing_errors')],
                             [22396, 31850, 8304, 79158, 0])
        self.assertEqual(sorted(self.inventory['mix_by_operator'].values()), [304, 608, 2400, 4992])

    def test_p9b_graph_device_statistics(self):
        obs = self.result['observations']['diagnostic']
        self.assertEqual((obs['record_count'], obs['window_count']), (256, 32))
        self.assertEqual(len(obs['applied_queue_proofs']), 8)
        self.assertAlmostEqual(float(obs['pooled']['ms']), 25.206657, places=6)
        self.assertAlmostEqual(float(obs['critical']['ms']), 25.213023, places=6)
        self.assertEqual(obs['critical']['endpoint'], 'target_graph_device')
        self.assertEqual(obs['critical']['stat_type'], 'median_window_max_rank')

    def test_receipt_capture_identity(self):
        for key, value in {'gate_sequence': 999, 'rank_set': [0], 'owners_observed': [],
                           'start_position_by_rank': {'0': 1}, 'graph_id': 999,
                           'plan_sha256': '0' * 64, 'capture_host': 'different-host',
                           'per_rank_graph_device_ms': {'0': 31.5}}.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                legacy.validate_and_bound_w8_routing_receipt_v2({**self.v2, key: value}, capture_evidence=self.trusted)
        stale = {**self.v2['same_window_observation'], 'measured_ms': 900}
        with self.assertRaises(ValueError):
            legacy.validate_and_bound_w8_routing_receipt_v2({**self.v2, 'same_window_observation': stale},
                                                            capture_evidence=self.trusted)

    def test_kda_graph_boundary(self):
        ledger = self.result['operator_family_ledgers']['KDA']
        self.assertEqual(ledger['factors_logical_write_bytes'], 46_399_488)
        self.assertEqual(ledger['mandatory_full_state_hbm_write_bytes'], 0)
        self.assertEqual(ledger['mandatory_seed_hbm_bytes'], 0)
        replay = a5.build_kda_resource_ledger(state_mode='full_state_replay', cold_seed=True)
        self.assertEqual(replay['mandatory_seed_hbm_bytes'], 247_463_936)
        self.assertEqual(replay['full_state_logical_write_bytes'], 247_463_936)

    def test_k17_weight_bytes(self):
        row = self.proof['k17']['ledger']
        self.assertEqual((row['full_weight_bytes'], row['shard_weight_bytes']), (1903165440, 237895680))

    def test_k17_network_bytes(self):
        row = self.proof['k17']['ledger']
        self.assertEqual((row['gather_tx_bytes'], row['exchange_tx_bytes']), (688128, 2168320))
        self.assertEqual(row['gather_rx_bytes'] + row['exchange_rx_bytes'], 2856448)

    def test_k17_cube_invariance(self):
        row = self.proof['k17']['ledger']
        self.assertEqual(row['cube_flops_full'], row['cube_flops_shard'])
        self.assertEqual(row['tile_count'] * row['tile_flops'], 15225323520)

    def test_k17_stage_dependency(self):
        for row in self.inventory['k17_stage_dependencies'].values():
            self.assertEqual([row[k] for k in ('gemm_tiles', 'lane_head_waits', 'lane_tail_notifies', 'logical_gemm_fanin')],
                             [55, 32, 32, 55])
        self.assertEqual(self.proof['k17']['certificate'].lower_ns, Fraction('67635.2'))
        self.assertEqual(self.proof['k17_link_400']['certificate'].lower_ns, Fraction('66615.04'))
        self.assertEqual(self.proof['k17']['certificate'].status, 'CONDITIONAL')

    def test_routing_transfer_guard(self):
        rows = self.result['p15_to_p9b_counterfactual']
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row['evidence_kind'], 'COUNTERFACTUAL_ROUTING_TRANSFER')
            self.assertIsNone(row['same_window_U'])
            self.assertIsNone(row['certified_instance_speedup'])
            self.assertIsNone(row['bound_violation'])

    def test_no_empirical_leakage(self):
        rates = {**self.rates, 'MTE2': replace(self.rates['MTE2'], value_si=1),
                 'Vector_instructions': replace(self.rates['Vector_instructions'], value_si=10**20)}
        altered = {**self.inventory, 'op_latency_ms': [-9.999] * self.inventory['op_count']}
        with patch.object(a5, 'load_p9b_profile_observations', side_effect=AssertionError('proof opened profiling')):
            new = a5.prove_nested_full_graph_bounds(altered, self.result['weight_inventory'], rates,
                                                   operation_demands=self.result['per_operation_rank0_demands'])
        self.assertEqual(new, self.proof)

    def test_w13_equal_rows_witness(self):
        proof = self.result['w13_non_identifiability']
        for expected, pair in zip((64, 56, 48), proof['constructive_witnesses']):
            many, one = pair['high_active_result'], pair['single_expert_result']
            self.assertEqual((many['total_rows'], one['total_rows']), (expected, expected))
            for field in ('total_work', 'short_tiles'):
                self.assertEqual(many[field], one[field])

    def test_w13_k1_geometry(self):
        row = a5.build_moe_resource_ledger([8] * 7)
        self.assertEqual((row['k1_chunk_rows'], row['k1_strips'], row['internal_strip_units']), (64, 8, 56))
        self.assertEqual(self.result['w13_non_identifiability']['geometry_by_version']['Wave7']['strips'], 4)

    def test_k14_split4_ledger(self):
        row = a5.build_c8_resource_ledger()
        self.assertEqual((row['sfa_mix_tiles'], row['partial_bytes_per_layer'], row['partial_logical_gm_rw_bytes']),
                         (32, 4210688, 160006144))
        self.assertEqual(row['partial_mandatory_hbm_bytes'], 0)

    def test_router_p9b_layout(self):
        row = a5.build_router_resource_ledger()
        self.assertEqual(row['partial_shape'], (16, 8, 64))
        self.assertEqual(row['partial_logical_gm_rw_bytes'], 65536)

    def test_b8_remote_row_floor(self):
        for row, expected, ms in zip(self.result['p15_to_p9b_counterfactual'], (6300, 6281, 6249, 6352),
                                     (0.261216, 0.260549, 0.259425, 0.263042)):
            b8 = row['b8_fixed_abi']
            self.assertEqual(b8['hottest_tx_rank'], 0)
            self.assertEqual(b8['remote_return_rows_by_rank'][0], expected)
            self.assertAlmostEqual(float(b8['bound_ns']/10**6), ms, places=6)
        self.assertIsNone(a5.build_b8_resource_ledger(tier='A_semantic')['bound_ns'])
        self.assertIsNone(a5.build_b8_resource_ledger(tier='A_partition')['bound_ns'])

    def test_logical_gm_not_hbm(self):
        logical = replace(weight(100000), demand_kind='LOGICAL_GM_READ', resource='GM', static_weight=False)
        flag_mixed = replace(logical, resource='HBM')
        old = a5.compute_resource_work_bound([weight(4000)], self.rates)
        for candidate in (logical, flag_mixed):
            self.assertEqual(a5.compute_resource_work_bound([weight(4000), candidate], self.rates), old)

    def test_sram_live_intervals(self):
        args = [a5.SRAMBuffer('A', 31, 0, 2, 16), a5.SRAMBuffer('B', 32, 2, 4, 16)]
        live = a5.validate_sram_liveness(args, 48, reserved=4, runtime=4, other_live=8)
        self.assertEqual((live['peak_live_bytes'], live['usable_bytes']), (32, 32))
        with self.assertRaises(ValueError):
            a5.validate_sram_liveness([args[0], replace(args[1], start=1)], 48)

    def test_dependency_window_bound(self):
        edges = [dependency('a', 'x'), dependency('a', 'y'), dependency('x', 'b'), dependency('y', 'b')]
        graph = a5.build_resource_dependency_graph(edges, 'A_ABI')
        x = a5.WindowWork('x', replace(weight(4000), static_weight=False))
        y = a5.WindowWork('y', replace(weight(8000, 'Y'), static_weight=False))
        self.assertEqual(a5.compute_dependency_window_bound(graph, 'a', 'b', [x, y], self.rates).lower_ns, 3)
        self.assertIsNone(a5.compute_dependency_window_bound(graph, 'x', 'b', [x, y], self.rates).lower_ns)
        chain = a5.build_resource_dependency_graph([dependency('a', 'x'), dependency('x', 'm'), dependency('m', 'y'), dependency('y', 'b')])
        windows = {('a', 'm'): a5.compute_dependency_window_bound(chain, 'a', 'm', [x], self.rates),
                   ('m', 'b'): a5.compute_dependency_window_bound(chain, 'm', 'b', [y], self.rates)}
        self.assertEqual(a5.compute_dependency_critical_path_bound(chain, windows=windows).lower_ns, 3)

    def test_pure_symbolic_critical_path_with_unqualified_capacity(self):
        graph = a5.build_resource_dependency_graph([dependency('a', 'work'), dependency('work', 'b')])
        topology_only = a5.compute_dependency_critical_path_bound(graph)
        self.assertEqual((topology_only.status, topology_only.lower_ns), ('SYMBOLIC_ONLY', None))
        for resource, unit, kind in (('HBM', 'B', 'MANDATORY_HBM_READ'), ('HCCS_TX', 'B', 'NETWORK_TX'),
                                     ('Cube_BF16', 'FLOP', 'CUBE_FLOP')):
            with self.subTest(resource=resource):
                bad = replace(self.rates[resource], value_si=1, evidence_kind='UNVERIFIED', is_proven_upper_capacity=False)
                d = replace(weight(4000), resource=resource, unit=unit, demand_kind=kind, static_weight=False)
                caps = {**self.rates, resource: bad}
                event = a5.compute_resource_work_bound([d], caps, 'A_ABI')
                window = a5.compute_dependency_window_bound(graph, 'a', 'b', [a5.WindowWork('work', d)], caps)
                cert = a5.compute_dependency_critical_path_bound(graph, {'work': event}, windows={('a', 'b'): window})
                self.assertEqual((cert.status, cert.lower_ns), ('SYMBOLIC_ONLY', None))
                self.assertEqual(len(cert.relaxed_symbolic_edges), 2)
                self.assertTrue(any(resource in condition for condition in cert.assumptions))

    def test_mixed_critical_path_records_symbolic_relaxations(self):
        graph = a5.build_resource_dependency_graph([dependency('a', 'b'), dependency('b', 'c'), dependency('c', 'd')])
        numeric = [a5.compute_resource_work_bound([weight(n)], self.rates, 'A_ABI') for n in (4000, 8000)]
        symbolic = a5.compute_resource_work_bound([weight(4000)], {}, 'A_ABI')
        windows = {('a', 'b'): numeric[0], ('b', 'c'): symbolic, ('c', 'd'): numeric[1]}
        cert = a5.compute_dependency_critical_path_bound(graph, {'b': symbolic}, windows=windows)
        self.assertEqual((cert.status, cert.lower_ns), ('CONDITIONAL', Fraction(3)))
        self.assertEqual(cert.relaxed_symbolic_edges,
                         ('event:b (resource_work, per_rank_max)', 'window:b->c (resource_work, per_rank_max)'))
        for edge in cert.relaxed_symbolic_edges:
            self.assertIn(f'Symbolic floor relaxed: {edge}', cert.assumptions)

    def test_nine_family_coverage(self):
        counts = self.inventory['family_counts']
        self.assertEqual(set(self.result['operator_family_ledgers']), set(a5.FAMILIES) | {'Embedding boundary', 'Final norm boundary'})
        self.assertEqual(sum(counts.values()), 2452)
        demands = self.result['per_operation_rank0_demands']
        families = self.result['family_resource_dependency_graphs']
        required = {
            'MoE W13/W2': {'ROUTING_DEPENDENT_CUBE_COEFFICIENT', 'ROUTING_DEPENDENT_WEIGHT_COEFFICIENT',
                          'VECTOR_LOGICAL_ELEMENTS_PER_ROW', 'SRAM_LIVE_ALLOCATION'},
            'KDA': {'CUBE_FLOP', 'MANDATORY_HBM_READ', 'LOGICAL_GM_WRITE', 'VECTOR_LOGICAL_ELEMENTS', 'SRAM_LIVE_ALLOCATION'},
            'C8 Attention': {'CUBE_FLOP_PER_KEY', 'LOGICAL_GM_READ_PER_KEY', 'CUBE_QK_FLOP_PER_PAIR',
                             'CUBE_PV_FLOP_PER_PAIR', 'LOGICAL_GM_READ_PER_PAIR', 'SRAM_LIVE_ALLOCATION'},
            'Dense/Shared GEMM': {'CUBE_FLOP', 'MANDATORY_HBM_READ', 'LOGICAL_GM_WRITE', 'VECTOR_LOGICAL_ELEMENTS'},
            'Split-K Router': {'CUBE_FLOP', 'LOGICAL_GM_READ', 'LOGICAL_GM_WRITE', 'VECTOR_LOGICAL_ELEMENTS'},
            'mHC': {'CUBE_FLOP', 'MANDATORY_HBM_READ', 'LOGICAL_GM_READ', 'VECTOR_LOGICAL_ELEMENTS'},
            'LMHead': {'CUBE_FLOP', 'MANDATORY_HBM_READ', 'NETWORK_TX', 'NETWORK_RX', 'SCALAR_LOGICAL_ELEMENTS'},
            'B8 SHMEM': {'NETWORK_TX', 'ROUTING_DEPENDENT_NETWORK_COEFFICIENT', 'SCALAR_LOGICAL_ELEMENTS', 'VECTOR_LOGICAL_ELEMENTS'},
            'TP AllReduce': {'NETWORK_TX', 'NETWORK_RX', 'LOGICAL_GM_READ', 'LOGICAL_GM_WRITE', 'VECTOR_LOGICAL_REDUCTION_BYTES'},
        }
        self.assertEqual(set(required), set(a5.FAMILIES))
        for family, kinds in required.items():
            with self.subTest(family=family):
                row = families[family]
                self.assertEqual(row['operation_count'], counts.get(family, 0))
                self.assertLessEqual(kinds, set(row['resource_demand_kinds']))
                for template in row['templates'].values():
                    self.assertTrue((a5.ROOT / template['source'].split(':', 1)[0]).exists())
                    self.assertTrue(template['edges'])
                    self.assertEqual(template['status'], 'SYMBOLIC_ONLY')
                    self.assertIsNone(template['internal_time_ns'])
                    self.assertEqual(template['precedence_order'], a5.build_resource_dependency_graph(
                        template['edges'], events=template['resources_by_event'])['order'])
        for row, op_demands in zip(self.inventory['operations'], demands, strict=True):
            self.assertIn(row['dependency_template'], families[row['family']]['templates'])
            self.assertTrue(any(d.demand_kind != 'LOGICAL_OUTPUT_EXTENT' for d in op_demands), row['op_id'])
            self.assertTrue(all(d.op_id == row['op_id'] and d.quantity > 0 for d in op_demands))
        self.assertEqual(families['TP AllReduce']['operation_count'], 0)
        ring = families['TP AllReduce']['external_protocol_demands']
        self.assertEqual((ring['tx_bytes_rank_average'], ring['vector_reduce_bytes_rank_average']), (172032, 86016))

    def test_li_k14_resource_demands_and_sync(self):
        demands = self.result['per_operation_rank0_demands']
        templates = self.result['family_resource_dependency_graphs']['C8 Attention']['templates']
        self.assertEqual(self.inventory['operations'][72]['op'], a5.LI_SCORE_OP)
        self.assertEqual(self.inventory['operations'][76]['op'], a5.SFA_SPLIT_OP)
        li = {d.demand_kind: d.quantity for d in demands[72]}
        self.assertEqual([li[k] for k in ('CUBE_FLOP_PER_KEY', 'LOGICAL_GM_READ_PER_KEY')], [65536, 132])
        self.assertEqual({d.resource: d.quantity for d in demands[72] if d.demand_kind == 'SRAM_LIVE_ALLOCATION'},
                         {'UB': 136704, 'L1': 65536, 'L0A': 32768, 'L0B': 32768, 'L0C': 262144})
        self.assertIn('CROSS_CORE_EVENT', {e.edge_kind for e in templates['li_score_mix']['edges']})
        sfa = {d.demand_kind: d.quantity for d in demands[76]}
        self.assertEqual([sfa[k] for k in ('CUBE_QK_FLOP_PER_PAIR', 'CUBE_PV_FLOP_PER_PAIR', 'LOGICAL_GM_READ_PER_PAIR',
                                         'LOGICAL_GM_WRITE', 'VECTOR_LOGICAL_ELEMENTS_PER_PAIR')],
                         [65536, 65536, 528, 4210688, 64])
        merge = templates['k14_split_combine']
        self.assertEqual(merge['resources_by_event']['combine_vector'], 'Vector')
        self.assertTrue(any(e.edge_kind == 'GM_COUNTER' and e.consumer == 'combine_load' for e in merge['edges']))
        self.assertIn(148224, [d.quantity for d in demands[77] if d.demand_kind == 'SRAM_LIVE_ALLOCATION'])

    def test_k16_parallel_activation_and_weight_branches(self):
        template = self.result['family_resource_dependency_graphs']['mHC']['templates']['k16_mixed_projection']
        graph = a5.build_resource_dependency_graph(template['edges'], events=template['resources_by_event'])
        arcs = graph['successors']
        self.assertTrue({'resident_l1', 'norm'} <= a5._reachable(arcs, 'cube_ready'))
        self.assertTrue({'norm', 'cube_ready'}.isdisjoint(a5._reachable(arcs, 'resident_l1')))
        self.assertNotIn('resident_l1', a5._reachable(arcs, 'norm'))
        self.assertIn('vec_ready', a5._reachable(arcs, 'norm'))
        for branch in ('resident_l1', 'norm', 'vec_ready'):
            self.assertIn('cube_gemm', a5._reachable(arcs, branch))

    def test_monotonicity_and_no_clamping(self):
        tiers = list(self.proof['tiers'].values())
        values = [p.lower_ns for p in tiers]
        self.assertEqual(values, sorted(values))
        contract = self.proof['contract']
        obs = {'endpoint': contract.endpoint, 'contract': contract, 'ms': Fraction(1),
               'stat_type': a5.CRITICAL_STAT, 'source': 'synthetic counterexample'}
        self.assertTrue(a5.compare_contract_compatible_observation(tiers[-1], contract, obs)['bound_violation'])
        self.assertLess(a5.compare_contract_compatible_observation(tiers[-1], contract, obs)['signed_residual_ns'], 0)

    def test_proof_certificate_provenance(self):
        certs = list(self.proof['tiers'].values()) + self.proof['abi_candidate_certificates']
        for cert in certs:
            self.assertTrue(cert.evidence_refs)
            self.assertTrue(cert.assumptions)
            self.assertTrue(cert.falsification_conditions)
            self.assertIsInstance(cert.lower_ns, Fraction)
        source = a5.ROOT / self.proof['k17']['exchange_window'].evidence_refs[0]
        self.assertIn('shmem_quiet', source.read_text(encoding='utf-8'))

    def test_tile_profiling_x10_counterfactual_isolated(self):
        altered = build_export(profile_scale=10)
        self.assertEqual({k: v for k, v in altered.items() if k != 'observations'},
                         {k: v for k, v in self.result.items() if k != 'observations'})
        self.assertEqual({k: v for k, v in altered['observations'].items() if k != 'profile'},
                         {k: v for k, v in self.result['observations'].items() if k != 'profile'})
        self.assertEqual(tuple(inspect.signature(a5.prove_nested_full_graph_bounds).parameters),
                         ('inventory', 'weights', 'capacities', 'operation_demands'))
        real, test = [r['observations']['profile'] for r in (self.result, altered)]
        for row, scaled in zip(real['tile_op_rows'], test['tile_op_rows'], strict=True):
            self.assertEqual(row['op_id'], scaled['op_id'])
            for field in ('median_tile_us', 'max_tile_p50_us'):
                self.assertEqual(scaled[field], row[field] * 10)
        self.assertEqual(test['persistent_kernel']['ms'], real['persistent_kernel']['ms'] * 10)
        self.assertEqual(test['persistent_kernel']['ordinal_max_rank_p50_ms'], real['persistent_kernel']['ordinal_max_rank_p50_ms'] * 10)
        self.assertEqual(test['persistent_kernel']['endpoint'], 'pk_static_main_0')
        self.assertEqual(set(test['persistent_kernel']), {'ms', 'ordinal_max_rank_p50_ms', 'endpoint', 'stat_type',
                                                          'ordinal_alignment_only', 'count'})

    def test_unqualified_capacity_cannot_issue_numeric_certificate(self):
        weights = self.result['weight_inventory']
        op_demands = self.result['per_operation_rank0_demands']
        graph = a5.build_resource_dependency_graph([dependency('a', 'work'), dependency('work', 'b')])
        for name, unit, kind in (('HBM', 'B', 'MANDATORY_HBM_READ'), ('HCCS_TX', 'B', 'NETWORK_TX'),
                                 ('Cube_BF16', 'FLOP', 'CUBE_FLOP')):
            capacity = self.rates[name]
            for evidence, flag in (('UNVERIFIED', False), ('UNVERIFIED', True), (capacity.evidence_kind, False)):
                with self.subTest(resource=name, evidence=evidence, flag=flag):
                    bad = replace(capacity, value_si=1, evidence_kind=evidence, is_proven_upper_capacity=flag)
                    injected = {**self.rates, name: bad}
                    d = replace(weight(1000), resource=name, unit=unit, demand_kind=kind, static_weight=False)
                    for certificate in (a5.compute_resource_work_bound([d], injected, 'A_ABI'),
                                        a5.compute_dependency_window_bound(graph, 'a', 'b', [a5.WindowWork('work', d)], injected)):
                        self.assertEqual(certificate.status, 'SYMBOLIC_ONLY')
                        self.assertIsNone(certificate.lower_ns)
                    good = weight(4000) if name != 'HBM' else replace(d, resource='HCCS_TX', demand_kind='NETWORK_TX')
                    self.assertIsNone(a5.compute_resource_work_bound([d, good], injected, 'A_ABI').lower_ns)
                    with self.assertRaisesRegex(ValueError, 'Unqualified upper capacity'):
                        a5.prove_nested_full_graph_bounds(self.inventory, weights, injected, operation_demands=op_demands)
                    with self.assertRaisesRegex(ValueError, 'Unqualified upper capacity'):
                        a5.prove_k17_dependency_bound(self.inventory, injected, link_gbs=400)
        unverified_link = replace(self.rates['HCCS_TX'], value_si=1, evidence_kind='UNVERIFIED', is_proven_upper_capacity=False)
        self.assertEqual(a5.build_b8_resource_ledger(bandwidth=unverified_link)['bound_status'], 'SYMBOLIC_ONLY')
        unverified_cube = replace(self.rates['Cube_BF16'], value_si=1, is_proven_upper_capacity=False)
        self.assertEqual(a5.compute_partition_wave_bound(55, 1024, 32, unverified_cube, source_ref='fixture').status,
                         'SYMBOLIC_ONLY')
        unverified_hbm = replace(self.rates['HBM'], value_si=1, is_proven_upper_capacity=False)
        with self.assertRaisesRegex(ValueError, 'Unqualified upper capacity'):
            legacy.validate_and_bound_w8_routing_receipt_v2(self.v2, capture_evidence=self.trusted,
                                                          capacities={'HBM': unverified_hbm})

    def test_must_fix_hbm_prefetch_and_proven_overflow(self):
        edges = [dependency('a', 'x'), dependency('x', 'b')]
        explicit = a5.WindowWork('x', weight(8000), True, True, 'wait+bypass reviewed')
        for tier in ('A_semantic', 'A_partition', 'A_ABI'):
            graph = a5.build_resource_dependency_graph(edges, tier)
            value = a5.compute_dependency_window_bound(graph, 'a', 'b', [explicit], self.rates).lower_ns
            self.assertEqual(value, 2 if tier == 'A_ABI' else None)
        graph = a5.build_resource_dependency_graph(edges, 'A_ABI')
        for change in ({'proof_ref': None}, {'wait_before_load': False}, {'l2_cache_bypass': False}, {'l2_cache_bypass': 'true'}):
            item = replace(explicit, **change)
            self.assertIsNone(a5.compute_dependency_window_bound(graph, 'a', 'b', [item], self.rates).lower_ns)
        graph = a5.build_resource_dependency_graph(edges, 'A_semantic')
        self.assertEqual(a5.compute_dependency_window_bound(graph, 'a', 'b', [explicit, explicit], self.rates,
                            on_chip_bytes=6000, spill_proof_ref='all eligible capacity counted').lower_ns, Fraction(1, 2))
        with self.assertRaises(ValueError):
            a5.compute_dependency_window_bound(graph, 'a', 'b', [explicit], self.rates, on_chip_bytes=6000)

    def test_must_fix_weight_bridge_and_alias(self):
        w = self.result['weight_inventory']
        self.assertEqual((w['legacy_common_bytes'], w['common_bytes'], w['comparison']['delta_bytes']),
                         (23_427_361_536, 23_440_962_928, 13_601_392))
        self.assertEqual({r['category']: r['delta_bytes'] for r in w['diff'] if r['delta_bytes']},
                         {'KDA_conv_W': 11599872, 'KDA_A_log_dt_bias': 1948416, 'rms_norm_rope_W': 19456,
                          'MoE_router_bias': 16800, 'mHC alpha/bias': 16848})
        repeats = [i for i in w['per_input_allocations'] if not i['first_use']]
        self.assertEqual(len(repeats), 312)
        self.assertTrue(all(i['alias_source'] for i in repeats))
        self.assertEqual(w['comparison']['self_parsed_ratio']['speedup_ceiling'], Fraction('3.40'))
        self.assertEqual(w['comparison']['legacy_ratio']['speedup_ceiling'], Fraction('3.40'))
        self.assertEqual((w['embedding']['distinct_cold_lower_bytes'], w['embedding']['logical_request_bytes']), (12288, 98304))

    def test_must_fix_fraction_rounding(self):
        exact = Fraction(340000000000000001, 100000000000000000)
        self.assertEqual(a5.ceil_speedup(exact, 1), Fraction('3.41'))
        self.assertEqual(legacy.ceil_2dp(exact), 3.41)
        self.assertEqual(a5.ceil_speedup(Fraction('3.40'), 1), Fraction('3.40'))

    def test_must_fix_pipeline_tiers_and_hf32(self):
        stages = [(1, 30, 2), (20, 1, 4), (3, 2, 40)]
        with self.assertRaises(ValueError):
            a5.compute_pipeline_bound(stages, 'A_semantic', source_ref='synthetic')
        p = a5.compute_pipeline_bound(stages, 'A_partition', source_ref='synthetic')
        self.assertEqual(p.lower_ns, 51)
        fixed = a5.compute_pipeline_bound([(2, 3, 4)] * 6, source_ref='synthetic')
        self.assertEqual(fixed.lower_ns, 29)
        self.assertGreaterEqual(self.rates['Cube_HF32'].value_si, self.rates['Cube_FP32'].value_si)
        self.assertEqual(self.rates['Cube_HF32'].evidence_kind, 'DECLARED_PEAK_ASSUMPTION')

    def test_must_fix_trial1_filter_and_alignment(self):
        def row(rank, phase='trial1', position=8961):
            return {'rank': rank, 'position': position, 'request': f'cmpl-10t-round-{phase}-{rank}-0-deadbeef',
                    'ms': {'graph_device': Fraction(rank + 1)}}
        base = [row(i) for i in range(8)]
        windows = a5._rank_timing_windows([row(0, 'trial10'), row(0, 'post-acceptance'), *base], 'trial1', expected_windows=1)
        self.assertEqual(len(windows[8961]), 8)
        with self.assertRaises(ValueError):
            a5._rank_timing_windows([*base[:-1], row(7, position=8963)], 'trial1')
        with self.assertRaises(ValueError):
            a5._rank_timing_windows([*base, base[-1]], 'trial1')

    def test_must_fix_receipt_strict_flags_and_unpaired(self):
        args = {'capture_evidence': self.trusted}
        for key in ('includes_lm_head', 'routing_conservation_verified', 'capture_identity_verified', 'observation_contract_verified'):
            with self.subTest(flag=key), self.assertRaises(ValueError):
                legacy.validate_and_bound_w8_routing_receipt_v2({**self.v2, key: 'false'}, **args)
        for receipt, validator in ((self.v1, legacy.validate_and_bound_w8_routing_receipt),
                                   (self.v2, legacy.validate_and_bound_w8_routing_receipt_v2)):
            paired = validator(receipt, **args)
            self.assertEqual([paired[k] for k in ('routing_conservation_verified', 'capture_identity_verified',
                                                  'observation_contract_verified')], [True, True, True])
            unpaired = validator({**receipt, 'per_rank_graph_device_ms': {}}, **args)
            self.assertEqual(unpaired['status'], 'unpaired')
            self.assertIsNone(unpaired['bound_violation'])
            self.assertIsNone(unpaired['certified_instance_speedup'])
            partial = {'0': receipt['per_rank_graph_device_ms']['0']}
            self.assertEqual(validator({**receipt, 'per_rank_graph_device_ms': partial}, **args)['status'], 'unpaired')

    def test_v2_rejects_noninteger_geometry_and_counts_before_coercion(self):
        for key, invalid in {'topk': 16.9, 'num_moe_layers': '75', 'window_tokens_per_rank': 8.0,
                             'experts_per_rank': '7', 'prefix_tokens': True, 'gate_sequence': 1.0,
                             'graph_id': True}.items():
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                legacy.validate_and_bound_w8_routing_receipt_v2({**self.v2, key: invalid}, capture_evidence=self.trusted)
        for invalid in (True, 0.0, '0'):
            receipt = copy.deepcopy(self.v2)
            receipt['per_rank_layer_groups']['0'][0][0] = invalid
            with self.subTest(count=invalid), self.assertRaisesRegex(ValueError, 'cumulative groups'):
                legacy.validate_and_bound_w8_routing_receipt_v2(receipt, capture_evidence=self.trusted)

    def test_p4_v2_factors_only_four_windows(self):
        archive = self.result['p15_p4_verified_windows']
        values = ((8, '11.645163776', 2.64), (12, '11.635136768', 2.65),
                  (16, '11.635136768', 2.65), (20, '11.625109760', 2.66))
        history = archive['historical_1R1W_archive']['windows']
        for row, v1, (step, exact, ceiling) in zip(archive['windows'], history, values, strict=True):
            with self.subTest(step=step):
                self.assertEqual((row['step'], v1['step']), (step, step))
                self.assertEqual(v1['evidence_type'], 'historical_superseded_1r1w')
                self.assertIsNone(v1['certified_instance_speedup'])
                proof = row['v2_proof']
                self.assertEqual(proof['status'], 'paired')
                self.assertEqual(Fraction(**proof['L_inst_ms_fraction']), Fraction(exact))
                self.assertEqual(proof['certified_instance_speedup'], ceiling)
                self.assertEqual(proof['hbm_ledger_bytes']['kda_full_state_write'], 0)
                self.assertEqual(proof['hbm_ledger_bytes']['kda_seed_read'], 247463936)
                self.assertAlmostEqual(v1['L_inst_ms'] - proof['L_inst_ms'], 0.061865984, places=9)
        cold_weights = {**self.v2, 'initial_residency_contract': 'cold_weights', 'same_window_observation': None}
        proof = legacy.validate_and_bound_w8_routing_receipt_v2(cold_weights)
        self.assertEqual(proof['status'], 'unpaired')
        self.assertTrue(all(proof['hbm_ledger_bytes'][k] == 0 for k in (
            'kda_seed_read', 'kda_full_state_write', 'li_unique_pool_read', 'sfa_unique_kv_read')))

    def test_p4_v1_capture_pairing_cannot_issue_certificate(self):
        v1 = legacy.validate_and_bound_w8_routing_receipt(self.v1, capture_evidence=self.trusted)
        self.assertTrue(v1['observation_contract_verified'])
        self.assertEqual(v1['status'], 'historical_superseded_1r1w')
        self.assertEqual(v1['lower_bound_metric']['evidence_type'], 'historical_superseded_1r1w')
        self.assertEqual(v1['lower_bound_metric']['stat_type'], 'historical_reference')
        self.assertIsNone(v1['same_window_comparison']['certified_instance_speedup'])
        self.assertIsNone(v1['certified_instance_speedup'])
        with patch.object(legacy, 'load_p15_capture_evidence', return_value=None):
            summary = legacy.load_and_prove_p15_116_captured_windows(ROUTES)
        self.assertEqual(summary['windows_proven_count'], 0)
        self.assertIsNone(summary['L_inst_range_ms'])
        self.assertIsNone(summary['ceiling_ratio_ceil_2dp_range'])
        self.assertEqual(summary['historical_1R1W_archive']['L_inst_range_ms'], [11.686976, 11.707030])

    def test_semantic_eight_rank_cold_weight_conservation(self):
        weights = self.result['weight_inventory']
        common = weights['common_bytes']
        expert = self.proof['mandatory_expert_bytes_per_layer_expert']
        full_head = self.proof['k17']['ledger']['full_weight_bytes']
        aggregate = 8 * common + 75 * 16 * expert + full_head
        self.assertEqual(self.proof['semantic_aggregate_mandatory_weight_bytes'], aggregate)
        exact_ns = Fraction(aggregate * a5.NS, 8 * self.rates['HBM'].value_si)
        self.assertEqual(exact_ns / 10**6, Fraction('7.423765852'))
        for tier in ('A_semantic', 'A_partition', 'A_ABI'):
            self.assertEqual(self.proof['tiers'][tier].lower_ns, exact_ns)

    def test_receipt_external_identity_is_required(self):
        result = legacy.validate_and_bound_w8_routing_receipt_v2({**self.v2, 'capture_identity_verified': True,
                                                                 'observation_contract_verified': True})
        self.assertEqual((result['capture_identity_verified'], result['observation_contract_verified']), (False, False))
        receipt = copy.deepcopy(self.v1)
        receipt['gate_sequence'] += 1
        with self.assertRaises(ValueError):
            legacy.validate_and_bound_w8_routing_receipt(receipt, capture_evidence=self.trusted)

    def test_transport_rate_is_conditional_and_context_matched(self):
        contract = self.proof['contract']
        k17 = self.proof['k17']['certificate']
        obs = {'endpoint': 'pk_static_main_0', 'contract': contract, 'stat_type': a5.CRITICAL_STAT,
               'source': 'mock', 'ms': 26}
        self.assertEqual(a5.compare_contract_compatible_observation(k17, contract, obs)['status'], 'unpaired')
        self.assertEqual(self.proof['k17']['source_contract']['peer_tx_completes_before_notify'], True)

    def test_export_roundtrip_remains_machine_readable(self):
        cert = serialize(self.proof['tiers']['A_partition'])
        self.assertEqual(Fraction(cert['lower_ns']['numerator'], cert['lower_ns']['denominator']),
                         self.proof['tiers']['A_partition'].lower_ns)
        self.assertIn('25.213023 ms', render_report(self.result))
