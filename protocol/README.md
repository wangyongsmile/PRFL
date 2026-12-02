# Protocol efficiency experiments

This directory accompanies the computation and communication tables in the PRFL paper. It measures one complete round of the implicit-matrix protocol with all roles running sequentially in one CPU process. The learning experiments are in the separate `learning/` directory at the repository root.

## Verify the published measurements

From this directory, the following command uses only the Python standard library and finishes without running the benchmarks:

```sh
python summarize.py --measurements measurements.csv --check paper_summary.csv
```

`measurements.csv` contains one row for each of the 30 formal PRFL and 10 formal component-control measurements. Each row gives the configuration, repetition, measured times and integer byte counts. Blank cells identify PRFL-specific metrics that do not apply to the controls. The command verifies five distinct repetitions for each configuration, converts bytes to MiB, and compares all 60 means and 60 sample standard deviations with `paper_summary.csv` at a tolerance of 10⁻¹² (absolute and relative). Add `--output recomputed.csv` to save the recomputed table. Warm-ups are excluded.

## Quick check

From this directory, use Python 3.12 in a virtual environment and run:

```sh
python -m pip install -r requirements.txt
python benchmark.py round
```

The quick round uses eight coordinates and six clients. The driver compares the complete protected ordering, the selected client IDs and the recovered integer sum with an independent plaintext calculation after timing the protocol. It also checks packet counts and serialized payload lengths. Four success flags appear under `verification`. Assertions must be enabled. Keys, shares, masks and encrypted payloads are generated afresh, kept in memory and omitted from the JSON output. Each run uses a temporary SQLite ledger for one-use state.

For the shared baseline of Tables 3–6, run:

```sh
python benchmark.py round --dimension 1000 --clients 10 --output results/one_round.json
```

In this configuration the recorded online traffic is 3,233,739 bytes (3.084 MiB). Execution time varies with the processor and filesystem.

## Reproduce the PRFL sweeps

```sh
python benchmark.py suite --output results/prfl
python summarize.py results/prfl --output results/prfl_summary.csv
```

The suite runs an excluded pilot, then five blocks with one fresh process per configuration in seeded shuffled order. Use a new output directory for each suite. The single shared configuration contributes to both axes.

| Sweep | Update dimension `d` | Client count `n` |
| --- | --- | --- |
| Table 3, dimension | 1,000, 3,000, 5,000, 21,840 | 10 |
| Table 4, clients | 1,000 | 10, 30, 50 |
| Table 6, communication | All six distinct combinations above | |

The workload is synthetic. For each participant, NumPy PCG64 uses `SeedSequence([20261015, participant_id])`; participant 0 supplies the guide. Each coordinate comes from a normal distribution with standard deviation 0.3, is clipped to [−1, 1], multiplied by 2²⁴ and rounded to the nearest integer with NumPy `rint`. All six arrays of client updates and guides were compared with the archived public inputs. Protocol randomness is independent of the workload seed.

The measured configuration uses a field of order 2¹²⁷−1, a scoring matrix of dimension `2d+2` represented by a rank-one update to the identity, five DKC authorities with threshold three, and client reconstruction threshold three. All clients upload before the server fixes the selected set of size `k = n // 2`. The server relays all `k²` encrypted selected shares. The three lowest selected client IDs then return valid reconstruction responses.

## Reproduce the Table 5 component controls

```sh
python -m pip install tenseal==0.3.16
python controls.py suite --output results/controls
python summarize.py results/prfl --controls results/controls --output results/combined_summary.csv
```

The component suite runs one excluded warm-up and five measurements per control. Individual checks are available as `python controls.py mpc` and `python controls.py ckks`. Only the CKKS control requires a compatible TenSEAL wheel. The MPC control uses ordinary Python integer operations.

Both controls use the same 1,000-coordinate workload, ten clients and five selected updates. CKKS uses TenSEAL with polynomial modulus degree 16,384, coefficient modulus bit sizes [60, 40, 40, 60], scale 2⁴⁰ and one evaluation thread. A central key holder opens the scores before selection. The benchmark checks maximum absolute errors for scores and the decoded aggregate against a tolerance of 10⁻³. The MPC control uses three-party additive sharing and an ideal local dealer for Beaver triples. It opens distances before selection and verifies exact field results. The controls have different trust and message-protection assumptions from PRFL.

## Reading the measurements

* `paper_summary.csv` gives the archived means and sample standard deviations (five measurements, divisor four). Each row names the scheme, configuration, metric and unit. This CSV was calculated from 30 original PRFL records and 10 original control records. The manuscript rounds times and traffic to the displayed precision.
* `preprocessing_s` covers fresh DKC work in PRFL. `binding_s` includes SQLite state reservation and local randomness at binding. `online_s` excludes both stages; `serial_total_s` includes all three. `upload_per_client_ms` averages client query-response processing over all participating clients. Training, network latency, process startup, the plaintext check and report writing are outside these timings.
* PRFL counts serialized authenticated envelopes per logical hop, including committee-internal messages, self-delivery and onward transmission of shares by the server. MiB means 2²⁰ bytes. CKKS traffic counts serialized cryptographic objects; MPC traffic counts unauthenticated field payloads. The online and preprocessing columns represent distinct traffic. Every round consumes fresh preprocessing.
* The recordings are single-process software measurements. The enlarged-parameter results measure protocol operation costs and do not measure end-to-end latency on IoT hardware. The implementation uses pinned public keys in one process, provides no network service and has not been audited for deployment.

## Source and dependencies

`implicit_protocol.py`, `private_delivery.py` and the retained finite-field operations in `field_ops.py` come from the protocol code used for the measurements. The portable drivers retain the timed operation sequence, envelope accounting, control operations and oracle checks. They generate public inputs in memory and write only public results. Host monitoring and archival path dependencies have been removed. The archived PRFL environment used Python 3.12, NumPy 2.3.5 and cryptography 50.0.2. The optional CKKS control used TenSEAL 0.3.16.

The project imports NumPy, cryptography and optionally TenSEAL as separately installed dependencies. The cryptographic transport fixture uses X25519, HKDF and AES-GCM from cryptography to implement the authenticated HPKE envelope described in RFC 9180.
