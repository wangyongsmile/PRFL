"""Measure a single PRFL round or all six paper configurations on a local CPU."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import secrets
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import implicit_protocol as m
from workload import CONFIGS, P, SCALE, SEED, public_vectors


def profile(d, n):
    K, tauK, tauC, k, q, width = 5, 3, 3, n // 2, 2*d+2, 16
    offline_fields = q*K*K + n*q*tauK + n*((5*q+1)*K*K + 5*q*tauK + K+1)
    offline_packets = 3*K*K + 3*n*tauK + n*(6*K*K+5*tauK+K+1)
    created_fields = n*n*d + n*q + n*(2*q+d+2) + k*k + tauC*d
    relay_fields = k*k*d
    created_packets = n*n+n+n+k+tauC
    return {'d': d, 'n': n, 'k': k, 'K': K, 'tau_K': tauK, 'tau_C': tauC,
            'responders': tauC, 'q': q, 'scale': SCALE, 'p': str(P), 'bound': 4*SCALE, 'alpha_max': 7,
            'offline_one_attempt_fields': offline_fields, 'offline_one_attempt_packets': offline_packets,
            'offline_one_attempt_payload_bytes': offline_fields*width,
            'online_payload_bytes': (created_fields+relay_fields)*width,
            'online_envelopes_created': created_packets, 'online_packets': created_packets+k*k,
            'relay_retransmission_packets': k*k, 'relay_payload_bytes': relay_fields*width,
            'planning_vector_bytes': (4*K*K+8*K+8*n+10)*q*64,
            'planning_note': 'Heuristic live-field headroom, not an upper bound or measured per-party RAM.'}


def public_context(envelope):
    """Read only 11 public LP strings; never retain ciphertext, values or keys."""
    raw = envelope.context
    assert raw.startswith(b'PRFLCTX\x01')
    position, parts = 8, []
    for _ in range(11):
        size = int.from_bytes(raw[position:position+4], 'big')
        position += 4
        parts.append(raw[position:position+size].decode('utf-8'))
        position += size
    return {'message_type': parts[1], 'crypto_sender': parts[5], 'crypto_recipient': parts[6]}


class WireCounter:
    def __init__(self):
        self.groups = defaultdict(lambda: {'packets': 0, 'wire_bytes': 0, 'payload_bytes': 0, 'envelope_overhead_bytes': 0})
        self.public_metadata_seconds = 0.0
        self.explicit_serialization_seconds = 0.0

    def add(self, envelope, scope, measured_size=None, hop_sender=None, hop_recipient=None, path=None):
        if measured_size is None:
            start = time.perf_counter()
            measured_size = len(envelope.wire_bytes())
            self.explicit_serialization_seconds += time.perf_counter() - start
        start = time.perf_counter()
        context = public_context(envelope)
        source = hop_sender or context['crypto_sender']
        destination = hop_recipient or context['crypto_recipient']
        message_type = context['message_type']
        key = (scope, path or message_type, message_type, source, destination,
               context['crypto_sender'], context['crypto_recipient'])
        group = self.groups[key]
        payload = len(envelope.ciphertext)-16
        group['packets'] += 1
        group['wire_bytes'] += measured_size
        group['payload_bytes'] += payload
        group['envelope_overhead_bytes'] += measured_size-payload
        self.public_metadata_seconds += time.perf_counter()-start

    def rows(self):
        names = ('scope', 'logical_path', 'message_type', 'hop_sender', 'hop_recipient', 'crypto_sender', 'crypto_recipient')
        return [dict(zip(names, key), **value) for key, value in sorted(self.groups.items())]

    def total(self, scope=None, path=None):
        rows = [value for key, value in self.groups.items()
                if (scope is None or key[0] == scope) and (path is None or key[1] == path)]
        return {name: sum(row[name] for row in rows)
                for name in ('packets', 'wire_bytes', 'payload_bytes', 'envelope_overhead_bytes')}


def measure_round(d, n, state_dir):
    rows, guide = public_vectors(d, n)
    ids = tuple(range(1, n + 1))
    updates = {i: tuple(row) for i, row in zip(ids, rows)}
    guide = tuple(guide)
    specification = profile(d, n)
    params = m.ImplicitParameters(n, d, 4*SCALE, 7, 3, dealers=5, dealer_threshold=3, scale=SCALE)
    phases, client_times, response_times = {}, {}, {}
    wire = WireCounter()

    def stage(label, operation, cumulative=False):
        started = time.perf_counter()
        result = operation()
        duration = time.perf_counter() - started
        if cumulative:
            phases[label] = phases.get(label, 0.0) + duration
        else:
            assert label not in phases
            phases[label] = duration
        return result, duration

    # Preserve original one-time wire_bytes() call and its audit counters. Only
    # derive public per-path totals from the original byte-count delta, avoiding
    # double-counting internal wire_bytes() calls used by authenticated manifests.
    original_packet = m.AuditTrace.packet
    def counted_packet(audit, phase, envelope):
        before = audit.wire_bytes
        original_packet(audit,phase,envelope)
        wire.add(envelope,'preprocessing',measured_size=audit.wire_bytes-before)
    with patch.object(m.AuditTrace, "packet", counted_packet):
        prepared,_ = stage('dkc_joint_preprocessing',lambda: m.prepare_offline(
            params,max_work_elements=specification['offline_one_attempt_fields'],capture_audit=False))
    assert not prepared.audit.private and not prepared.audit.packets and not prepared.audit.endpoints


    def bind_server():
        ledger = m.SQLiteLedger(state_dir/'consumed.sqlite')
        binding = m.make_binding(prepared.server_setup,secrets.token_hex(24),hashlib.sha256(b'public-synthetic-efficiency-20261015').hexdigest())
        return ledger,binding,m.AggregationServer(prepared.server_setup,binding,ledger)
    (ledger,binding,server),_ = stage('binding_as_sqlite',bind_server)
    for i,client in prepared.clients.items():
        stage('binding_clients_sqlite_and_local_randomness',lambda c=client: c.bind_session(binding,binding.round_id,binding.model_hash,ledger),True)
    queries,_ = stage('as_query_and_perturbation',lambda: server.issue_queries(guide,tuple(secrets.randbelow(P) for _ in range(d))))
    stage('query_wire_serialization_and_accounting',lambda: [wire.add(packet.envelope,'online',path='AS_query_to_client') for packet in queries.values()])
    for i,client in prepared.clients.items():
        upload,client_times[i] = stage('clients_answer_query_all',lambda c=client,j=i: c.answer_query(queries[j],updates[j]),True)
        def upload_wires(packet=upload,j=i):
            wire.add(packet.envelope,'online',path='client_core_upload_to_AS')
            for inner in packet.encrypted_shares:
                wire.add(inner.envelope,'online',hop_sender=f'C{j}',hop_recipient='AS',path='client_inner_share_upload_to_AS')
        stage('upload_wire_serialization_and_accounting',upload_wires,True)
        stage('as_accept_upload_and_score_all',lambda packet=upload: server.accept_upload(packet),True)
    selections,_ = stage('as_topk_freeze_and_forward_prepare',lambda: server.select(n//2))
    def relay_wires():
        for i,packet in selections.items():
            wire.add(packet.envelope,'online',path='AS_selection_to_selected_holder')
            for inner in packet.forwarded_shares:
                wire.add(inner.envelope,'online',hop_sender='AS',hop_recipient=f'C{i}',path='AS_inner_share_relay_to_selected_holder')
    stage('selection_relay_wire_serialization_and_accounting',relay_wires)
    for i in server.selection.selected_ids[:3]:
        response,response_times[i] = stage('selected_clients_validate_decrypt_and_respond',lambda j=i: prepared.clients[j].answer_selection(selections[j]),True)
        stage('response_wire_serialization_and_accounting',lambda packet=response: wire.add(packet.envelope,'online',path='selected_holder_response_to_AS'),True)
        stage('as_accept_response_decrypt',lambda packet=response: server.accept_response(packet),True)
    result,_ = stage('as_threshold_reconstruct_and_aggregate',server.finalize)


    # Plaintext oracle and full ranking verification run only after all timing.

    distances = {i: sum((v-h)**2 for v,h in zip(updates[i],guide)) for i in ids}
    plain_order = tuple(sorted(ids,key=lambda i:(distances[i],i)))
    anchor = min(ids)
    protected_order = tuple(sorted(ids,key=lambda i:(m.center_lift(server.scores[i]-server.scores[anchor],P),i)))
    expected_ids = tuple(sorted(plain_order[:n//2]))
    expected_sum = tuple(sum(updates[i][j] for i in expected_ids) for j in range(d))
    assert plain_order == protected_order
    assert result.selected_ids == expected_ids and result.integer_sum == expected_sum
    assert tuple(sorted(server.responses)) == result.selected_ids[:3]
    assert server.status == 'COMPLETE' and len(server.uploads)==n


    offline,online,total = wire.total('preprocessing'),wire.total('online'),wire.total()
    relay = wire.total('online','AS_inner_share_relay_to_selected_holder')
    assert offline['packets']==prepared.audit.packet_count and offline['wire_bytes']==prepared.audit.wire_bytes
    assert online['packets']==specification['online_packets']
    assert online['payload_bytes']==specification['online_payload_bytes']
    assert relay['packets']==specification['relay_retransmission_packets']
    no_rejections = len(prepared.audit.public_accepts)==n and all(x['accepted'] for x in prepared.audit.public_accepts)
    if no_rejections:
        assert offline['packets']==specification['offline_one_attempt_packets']
        assert offline['payload_bytes']==specification['offline_one_attempt_payload_bytes']
    serial_total = sum(phases.values())
    offline_seconds = phases['dkc_joint_preprocessing']
    binding_seconds = phases['binding_as_sqlite']+phases['binding_clients_sqlite_and_local_randomness']
    wire_seconds = sum(v for key,v in phases.items() if key.endswith('serialization_and_accounting'))
    derived = {'preprocessing_seconds': offline_seconds,'binding_seconds': binding_seconds,
               'online_excluding_binding_seconds': serial_total-offline_seconds-binding_seconds,
               'online_including_binding_seconds': serial_total-offline_seconds,
               'total_serial_stage_seconds': serial_total,
               'client_answer_query_mean_seconds': phases['clients_answer_query_all']/n,
               'selected_response_mean_seconds': phases['selected_clients_validate_decrypt_and_respond']/3,
               'binding_client_mean_seconds': phases['binding_clients_sqlite_and_local_randomness']/n,
               'explicit_online_wire_stage_seconds': wire_seconds}
    return {
        'd': d, 'n': n, 'k': n // 2,
        'phases_seconds': phases, 'derived': derived,
        'communication': {'preprocessing': offline, 'online': online, 'total': total, 'relay': relay},
        'verification': {'full_protected_ranking_matches': True, 'selected_set_matches': True,
                         'integer_sum_exact': True, 'threshold_recovery': len(result.responders) == 3},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    single = commands.add_parser('round', help='Run one fresh round; defaults are a quick smoke check.')
    single.add_argument('--dimension', type=int, default=8)
    single.add_argument('--clients', type=int, default=6)
    single.add_argument('--output', type=Path, help='Optional new JSON file for public metrics.')
    suite = commands.add_parser('suite', help='Run the excluded pilot then 30 formal rounds in fresh processes.')
    suite.add_argument('--output', type=Path, required=True, help='New result directory.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Remove -O; the benchmark validates each round using assertions.')
    if args.command == 'round':
        if args.dimension < 1 or args.clients < 6:
            parser.error('Use a positive dimension and at least 6 clients for k=floor(n/2) and tau_C=3.')
        if args.output and args.output.exists():
            parser.error('Choose a new output file.')
        with tempfile.TemporaryDirectory() as state:
            record = measure_round(args.dimension, args.clients, Path(state))
        encoded = json.dumps(record, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', encoding='utf-8') as stream:
                stream.write(encoded + '\n')
        else:
            print(encoded)
        return

    args.output.mkdir(parents=True, exist_ok=False)
    script = str(Path(__file__).resolve())

    def launch(d, n, name):
        print(f'{name}: d={d}, n={n}', flush=True)
        subprocess.run([sys.executable, "-B", script, 'round', '--dimension', str(d), '--clients', str(n),
                        '--output', str(args.output / (name + '.json'))], check=True)

    launch(1000, 10, 'pilot')
    ordering = random.Random(SEED)
    for repetition in range(1, 6):
        batch = list(CONFIGS)
        ordering.shuffle(batch)
        for d, n in batch:
            launch(d, n, f'formal_d{d}_n{n}_r{repetition}')


if __name__ == '__main__':
    main()
