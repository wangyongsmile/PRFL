"""Summarize the six efficiency configurations and optional CKKS/MPC control runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

from workload import CONFIGS

MIB = 2**20


def prfl_metrics(result):
    checks = result['verification']
    if not all(checks[key] for key in ('full_protected_ranking_matches', 'selected_set_matches', 'integer_sum_exact')):
        raise ValueError('PRFL correctness check failed')
    timings = result['derived']
    traffic = result['communication']
    return {
        'preprocessing_s': timings['preprocessing_seconds'],
        'binding_s': timings['binding_seconds'],
        'online_s': timings['online_excluding_binding_seconds'],
        'serial_total_s': timings['total_serial_stage_seconds'],
        'upload_per_client_ms': 1e3 * timings['client_answer_query_mean_seconds'],
        'online_MiB': traffic['online']['wire_bytes'] / MIB,
        'preprocessing_MiB': traffic['preprocessing']['wire_bytes'] / MIB,
        'total_MiB': traffic['total']['wire_bytes'] / MIB,
    }


def control_metrics(result):
    checks = result['validation']
    if not (checks['ranking_matches'] and checks['selection_matches']):
        raise ValueError('Control selection check failed')
    if result['backend'] == 'ckks' and not (checks['approximate_sum_passed'] and checks['approximate_scores_passed']):
        raise ValueError('CKKS error tolerance exceeded')
    if result['backend'] == 'mpc' and not (checks['scores_exact'] and checks['integer_sum_exact']):
        raise ValueError('MPC integer check failed')
    return {
        'preprocessing_s': result['preprocessing_seconds'],
        'online_s': result['online_seconds'],
        'serial_total_s': result['serial_total_seconds'],
        'online_MiB': result['online_bytes'] / MIB,
        'preprocessing_MiB': result['preprocessing_bytes'] / MIB,
        'total_MiB': (result['preprocessing_bytes'] + result['online_bytes']) / MIB,
    }


def summaries(scheme, d, n, runs):
    for metric in runs[0]:
        values = [run[metric] for run in runs]
        yield {'scheme': scheme, 'd': d, 'n': n, 'k': n // 2, 'runs': len(runs),
               'metric': metric, 'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values)}


def read_run(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_measurements(path):
    """Read the public, one-row-per-repetition CSV in its original measurement units."""
    configurations = [('prfl', d, n) for d, n in CONFIGS] + [('ckks', 1000, 10), ('mpc', 1000, 10)]
    batches = {key: {} for key in configurations}
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            scheme, d, n = row['scheme'], int(row['d']), int(row['n'])
            batch = batches.get((scheme, d, n))
            rep = int(row['repetition'])
            if batch is None or int(row['k']) != n // 2 or rep not in range(1, 6) or rep in batch:
                raise ValueError(f'Unexpected configuration or repetition: {scheme}, d={d}, n={n}, r={rep}')
            names = ['preprocessing_s', 'binding_s', 'online_s', 'serial_total_s', 'upload_per_client_ms']
            if scheme != 'prfl':
                if row['binding_s'] or row['upload_per_client_ms']:
                    raise ValueError('Control measurement includes a PRFL-only metric')
                names = ['preprocessing_s', 'online_s', 'serial_total_s']
            values = {key: float(row[key]) for key in names}
            if not all(math.isfinite(x) and x >= 0 for x in values.values()):
                raise ValueError('Runtime values must be finite and nonnegative')
            online, offline, total = (int(row[key]) for key in ('online_bytes', 'preprocessing_bytes', 'total_bytes'))
            if min(online, offline) < 0 or online + offline != total:
                raise ValueError('Invalid byte counts')
            values.update(online_MiB=online / MIB, preprocessing_MiB=offline / MIB, total_MiB=total / MIB)
            batch[rep] = values
    rows = []
    for (scheme, d, n), batch in batches.items():
        if len(batch) != 5:
            raise ValueError(f'Expected five measurements for {scheme}, d={d}, n={n}; found {len(batch)}')
        rows.extend(summaries(scheme, d, n, [batch[r] for r in range(1, 6)]))
    return rows


def check_summary(rows, reference):
    def indexed(records):
        table = {}
        for row in records:
            key = (row['scheme'], int(row['d']), int(row['n']), int(row['k']), int(row['runs']), row['metric'])
            if key in table:
                raise ValueError(f'Duplicate summary key: {key}')
            table[key] = (float(row['mean']), float(row['sample_sd']))
        return table

    actual = indexed(rows)
    with reference.open(encoding='utf-8', newline='') as handle:
        expected = indexed(csv.DictReader(handle))
    if actual.keys() != expected.keys():
        raise ValueError(f'Summary configurations or metrics differ: {actual.keys() ^ expected.keys()}')
    for key in actual:
        for label, value, target in zip(('mean', 'sample_sd'), actual[key], expected[key]):
            if not math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f'{key} {label}: computed {value}, expected {target}')
    print(f'Verified {len(actual)} means and {len(actual)} sample standard deviations.', file=sys.stderr)


def read_suite(rounds, controls):
    rows = []
    for d, n in CONFIGS:
        batch = []
        for r in range(1, 6):
            result = read_run(rounds / f'formal_d{d}_n{n}_r{r}.json')
            if (result['d'], result['n'], result['k']) != (d, n, n // 2):
                raise ValueError('Configuration does not match file name')
            batch.append(prfl_metrics(result))
        rows.extend(summaries('prfl', d, n, batch))
    if controls:
        for backend in ('ckks', 'mpc'):
            batch = []
            for r in range(1, 6):
                result = read_run(controls / f'{backend}_r{r}.json')
                if (result['backend'], result['d'], result['n'], result['k']) != (backend, 1000, 10, 5):
                    raise ValueError('Component configuration does not match file name')
                batch.append(control_metrics(result))
            rows.extend(summaries(backend, 1000, 10, batch))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rounds', type=Path, nargs='?', help='Output of benchmark.py suite.')
    parser.add_argument('--controls', type=Path, help='Optional output of controls.py suite.')
    parser.add_argument('--output', type=Path, help='New summary CSV file; defaults to stdout.')
    parser.add_argument('--measurements', type=Path, help='Public per-repetition CSV containing all three schemes.')
    parser.add_argument('--check', type=Path, help='Verify all means and sample SDs against this summary CSV.')
    args = parser.parse_args()
    if (args.rounds is None) == (args.measurements is None):
        parser.error('Supply either a PRFL suite output directory or --measurements.')
    if args.measurements and args.controls:
        parser.error('--controls applies only to a PRFL suite output directory.')
    rows = (read_measurements(args.measurements) if args.measurements
            else read_suite(args.rounds, args.controls))
    if args.check:
        check_summary(rows, args.check)
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='') as handle:
            write_rows(rows, handle)
    elif not args.check:
        write_rows(rows, sys.stdout)


def write_rows(rows, handle):
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
