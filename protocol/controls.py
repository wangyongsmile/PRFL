"""Component controls at d=1000, n=10 with the same synthetic inputs as PRFL."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

from workload import P, SCALE, public_vectors


class Meter:
    def __init__(self):
        self.times = defaultdict(float)
        self.messages = []

    def call(self, phase, fn, *args, **kwargs):
        start = time.perf_counter()
        value = fn(*args, **kwargs)
        self.times[phase] += time.perf_counter() - start
        return value

    def send(self, stage, path, payload):
        self.messages.append({"stage": stage, "logical_path": path, "bytes": len(payload)})
        return payload

    def field(self, stage, path, values):
        payload = b"".join(int(v % P).to_bytes(16, "big") for v in values)
        self.send(stage, path, payload)
        return [int.from_bytes(payload[i:i+16], "big") for i in range(0, len(payload), 16)]


def oracle(updates, guide, scores, selected, aggregate, approximate=False):
    exact_scores = [sum((x-y)**2 for x, y in zip(row, guide)) for row in updates]
    order = sorted(range(10), key=lambda i: (exact_scores[i], i))
    observed = sorted(range(10), key=lambda i: (scores[i], i))
    expected = [sum(updates[i][j] for i in order[:5]) for j in range(1000)]
    result = {"ranking_matches": observed == order, "selection_matches": sorted(selected) == sorted(order[:5]),
              "selected_ids": [i+1 for i in sorted(selected)]}
    if approximate:
        error = max(abs(a - e/SCALE) for a, e in zip(aggregate, expected))
        score_error = max(abs(a - e/SCALE**2) for a, e in zip(scores, exact_scores))
        result.update(aggregate_max_absolute_error=error, score_max_absolute_error=score_error,
                      aggregate_tolerance=1e-3, score_tolerance=1e-3,
                      approximate_sum_passed=error < 1e-3, approximate_scores_passed=score_error < 1e-3,
                      integer_sum_exact=False)
        assert error < 1e-3 and score_error < 1e-3
    else:
        result.update(integer_sum_exact=aggregate == expected, scores_exact=scores == exact_scores)
        assert aggregate == expected and scores == exact_scores
    assert observed == order and sorted(selected) == sorted(order[:5])
    return result


def ckks(updates, guide, meter):
    import tenseal as ts
    clients = [[v/SCALE for v in row] for row in updates]
    reference = [v/SCALE for v in guide]

    def setup():
        private = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=16384,
                             coeff_mod_bit_sizes=[60, 40, 40, 60], n_threads=1)
        private.global_scale = 2**40
        private.generate_galois_keys()
        private.generate_relin_keys()
        public = private.copy()
        public.make_context_public()
        assert private.has_secret_key() and not public.has_secret_key()
        return private, public

    private, public = meter.call("preprocessing_key_setup", setup)

    def context_distribution():
        encoded = public.serialize(save_public_key=True, save_secret_key=False,
                                   save_galois_keys=True, save_relin_keys=True)
        for recipient in [f"C{i}" for i in range(1, 11)] + ["AS"]:
            meter.send("preprocessing", f"keyholder->{recipient}:public-evaluation-context", encoded)
        return len(encoded)

    context_size = meter.call("preprocessing_serialization", context_distribution)
    encrypted = []
    for i, values in enumerate(clients, 1):
        value = meter.call("client_encryption", ts.ckks_vector, public, values)
        payload = meter.call("online_serialization", value.serialize)
        meter.send("online", f"C{i}->AS:encrypted-update", payload)
        encrypted.append(meter.call("online_deserialization", ts.ckks_vector_from, public, payload))

    def score():
        out = []
        for value in encrypted:
            diff = value-reference
            out.append((diff*diff).sum())
        return out

    protected = meter.call("protected_distance", score)
    scores = []
    for i, value in enumerate(protected, 1):
        payload = meter.call("online_serialization", value.serialize)
        meter.send("online", f"AS->keyholder:score-{i}", payload)
        decoded = meter.call("online_deserialization", ts.ckks_vector_from, private, payload)
        scores.append(meter.call("score_opening", lambda: float(decoded.decrypt()[0])))
    selected = meter.call("plaintext_topk", lambda: sorted(range(10), key=lambda i: (scores[i], i))[:5])
    # Selection notification is explicit and deterministic; no encrypted top-k.
    payload = meter.call("online_serialization", lambda: b"".join((i+1).to_bytes(4, "big") for i in selected))
    meter.send("online", "keyholder->AS:selected-ids", payload)

    def aggregate():
        result = encrypted[selected[0]]
        for i in selected[1:]:
            result = result + encrypted[i]
        return result

    combined = meter.call("selected_aggregation", aggregate)
    payload = meter.call("online_serialization", combined.serialize)
    meter.send("online", "AS->keyholder:encrypted-aggregate", payload)
    received = meter.call("online_deserialization", ts.ckks_vector_from, private, payload)
    output = meter.call("aggregate_opening", received.decrypt)
    checked = meter.call("oracle_excluded", oracle, updates, guide, scores, selected, output, True)
    return {"validation": checked, "parameters": {"poly_modulus_degree": 16384,
            "coeff_mod_bit_sizes": [60,40,40,60], "global_scale_bits": 40, "n_threads": 1},
            "unique_public_context_bytes": context_size,
            "scope": "TenSEAL CKKS component control, fresh centralized secret key each run; public reference; keyholder opens scores and aggregate; no encrypted top-k, threshold decryption, distributed key generation, HPKE or network",
            "preprocessing_note": "Serialized public/evaluation context counted on 11 logical deliveries to n clients and AS; one unique context size also reported. Context loading at these recipients is not simulated (shared public context). Key setup could be reused in a deployment but is not amortized here.",
            "runtime_libraries": {"tenseal": ts.__version__}}


def mpc(updates, guide, meter):
    parties, n, d = 3, 10, 1000
    rng = secrets.SystemRandom()

    def share(secret):
        a = [rng.randrange(P) for _ in secret]
        b = [rng.randrange(P) for _ in secret]
        return [a, b, [(v-x-y) % P for v,x,y in zip(secret,a,b)]]

    def triple():
        a = [rng.randrange(P) for _ in range(n*d)]
        b = [rng.randrange(P) for _ in range(n*d)]
        return share(a), share(b), share([(x*y) % P for x,y in zip(a,b)])

    aa, bb, cc = meter.call("preprocessing_trusted_triples", triple)
    for party in range(parties):
        values = meter.call("preprocessing_serialization", meter.field, "preprocessing",
                            f"trusted-dealer->P{party+1}:triple-shares", aa[party]+bb[party]+cc[party])
        aa[party], bb[party], cc[party] = values[:n*d], values[n*d:2*n*d], values[2*n*d:]
    clients = []
    for i, row in enumerate(updates, 1):
        shared = meter.call("input_sharing", share, row)
        clients.append([meter.call("online_serialization", meter.field, "online", f"C{i}->P{j+1}:input-shares", s)
                        for j,s in enumerate(shared)])
    gh = meter.call("input_sharing", share, guide)
    gh = [meter.call("online_serialization", meter.field, "online", f"guide-owner->P{j+1}:guide-shares", s)
          for j,s in enumerate(gh)]

    def masked_differences():
        diffs = [[(clients[i][party][j]-gh[party][j]) % P for i in range(n) for j in range(d)] for party in range(parties)]
        return [[(x-a) % P for x,a in zip(diffs[j],aa[j])] for j in range(parties)], [[(x-b) % P for x,b in zip(diffs[j],bb[j])] for j in range(parties)]

    es, fs = meter.call("protected_distance", masked_differences)
    # Every party already owns its own share; only the six non-self paths send.
    for sender in range(parties):
        for recipient in range(parties):
            if sender != recipient:
                meter.call("online_serialization", meter.field, "online", f"P{sender+1}->P{recipient+1}:open-e-f", es[sender]+fs[sender])

    def multiply_and_sum():
        e = [sum(v) % P for v in zip(*es)]
        f = [sum(v) % P for v in zip(*fs)]
        out = []
        for party in range(parties):
            zz = [(c+u*b+v*a+(u*v if party==0 else 0)) % P for c,u,b,v,a in zip(cc[party],e,bb[party],f,aa[party])]
            out.append([sum(zz[i*d:(i+1)*d]) % P for i in range(n)])
        return out

    ss = meter.call("protected_distance", multiply_and_sum)
    ss = [meter.call("online_serialization", meter.field, "online", f"P{j+1}->selector:score-shares", s) for j,s in enumerate(ss)]
    scores = meter.call("score_opening", lambda: [sum(v) % P for v in zip(*ss)])
    selected = meter.call("plaintext_topk", lambda: sorted(range(n), key=lambda i: (scores[i], i))[:5])
    for party in range(parties):
        meter.call("online_serialization", meter.field, "online", f"selector->P{party+1}:selected-ids", [i+1 for i in selected])
    totals = meter.call("selected_aggregation", lambda: [[sum(clients[i][party][j] for i in selected) % P for j in range(d)] for party in range(parties)])
    totals = [meter.call("online_serialization", meter.field, "online", f"P{j+1}->output:aggregate-share", s) for j,s in enumerate(totals)]

    def finish():
        values = [sum(v) % P for v in zip(*totals)]
        return [v if v <= P//2 else v-P for v in values]

    aggregate = meter.call("aggregate_opening", finish)
    checked = meter.call("oracle_excluded", oracle, updates, guide, scores, selected, aggregate)
    return {"validation": checked, "parameters": {"parties": parties, "prime": str(P), "field_bytes": 16},
            "scope": "Exact additive/Beaver arithmetic component control with ideal trusted dealer and passive parties; opens exact distances; plaintext top-k; no distributed triple generation, authentication, threshold availability, network or malicious security",
            "preprocessing_note": "Fresh CSPRNG Beaver triples generated once and consumed once per measurement; triple share payload delivered to each of three parties. All-to-all openings counted on six non-self paths; local shares do not incur a transmission. Local shared-memory opening arithmetic is evaluated once, not at every party."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['ckks', 'mpc', 'suite'])
    parser.add_argument('--output', type=Path, help='New JSON file for a single run or a new directory for the suite.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Remove -O to run the verification checks.')
    if args.output and args.output.exists():
        parser.error('Choose a new output file.')
    if args.backend == 'suite':
        if args.output is None:
            parser.error('The suite requires a new output directory via --output.')
        args.output.mkdir(parents=True, exist_ok=False)
        script = str(Path(__file__).resolve())
        for suffix in ['warmup', *[f'r{i}' for i in range(1, 6)]]:
            for backend in ('ckks', 'mpc'):
                path = args.output / f'{backend}_{suffix}.json'
                print(f'{backend}: {suffix}', flush=True)
                subprocess.run([sys.executable, "-B", script, backend, '--output', str(path)], check=True)
        return
    updates, guide = public_vectors(1000, 10)
    meter = Meter()
    component = ckks if args.backend == 'ckks' else mpc
    details = component(updates, guide, meter)
    phases = {key:value for key,value in meter.times.items() if key != 'oracle_excluded'}
    offline = sum(t for key,t in phases.items() if key.startswith('preprocessing'))
    result = {
        'backend': args.backend, 'd': 1000, 'n': 10, 'k': 5,
        'phases_seconds': phases, 'preprocessing_seconds': offline,
        'online_seconds': sum(phases.values()) - offline, 'serial_total_seconds': sum(phases.values()),
        'online_bytes': sum(x['bytes'] for x in meter.messages if x['stage'] == 'online'),
        'preprocessing_bytes': sum(x['bytes'] for x in meter.messages if x['stage'] == 'preprocessing'),
        **details,
    }
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(encoded + '\n')
    else:
        print(encoded)


if __name__ == '__main__':
    main()
