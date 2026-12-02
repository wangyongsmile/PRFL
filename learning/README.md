# Learning experiments

These PyTorch simulations reproduce the training setup for three MNIST studies: paired robust-aggregation baselines, reference-dataset sensitivity and component ablation. The generic runner also accepts Fashion-MNIST, CIFAR-10 and CIFAR-100. Original per-round records for the early four-dataset experiments are unavailable; supported dataset names alone do not establish a replay of those runs. See [the results and their provenance](../results/README.md).

## Installation and smoke test

Run the commands below inside `learning/`. Use Python 3.10 or newer and install a compatible PyTorch/torchvision pair. The public package was smoke-tested on CPU with Python 3.12, PyTorch 2.11.0 and torchvision 0.26.0. The datasets are fetched by torchvision on first use of a named benchmark. Pass `--data-dir` to select a cache; for MNIST its extracted image files belong under `<data-dir>/mnist/MNIST/raw/`.

```bash
python -m pip install -r requirements.txt
python run_experiment.py --dataset fake --device cpu --epochs 1 --local-steps 1 --reference-steps 1 --num-users 4 --partition iid --selected-count 2 --tau-c 2 --reference-size 20 --reference-pool-size 40 --reference-minibatches 2 --reference-nested-sampling --fairness-eval-clients -1 --no-download --data-dir ./data --output-dir ./results/smoke --run-name smoke
```

The smoke test uses synthetic images and writes `results/smoke/smoke/round_metrics.csv` and `summary.json`. Use `--device cuda` for longer training on a CUDA-enabled installation. Start a fresh output directory when switching configurations.

## Controlled baselines

The reported paired comparison uses seed 1, 30 global rounds, ten participating clients and five poisoning clients. For each setting, the reported accuracy and attack success rate (ASR) are averages over rounds 21–30. Targeted ASR counts predictions equal to `9 - y`. Sign-flipping ASR counts misclassifications. The training controls include the initial model, client partition, identities of the malicious clients and training schedule. The runner also records pairing hashes. PRFL and FLTrust use the same 600 reference examples with their respective estimator and aggregation rules.

Five methods run with only the Python dependencies above. For example:

```bash
python run_baseline_formal.py --condition noniid_targeted --seed 1 --methods fedavg median trimmed_mean fltrust prfl --device cpu --output-dir ./results/baselines
```

The sixth method, FoundationFL, uses the synthetic-update generator from [CRYPTO-KU/FL-Byzantine-Library](https://github.com/CRYPTO-KU/FL-Byzantine-Library/tree/1a967b9a27abb605b739b8cf4a735036b088e910). To include it, obtain that checkout separately and make its root importable. The following commands use a POSIX shell:

```bash
git clone https://github.com/CRYPTO-KU/FL-Byzantine-Library.git ../FL-Byzantine-Library
git -C ../FL-Byzantine-Library checkout --detach 1a967b9a27abb605b739b8cf4a735036b088e910
export PYTHONPATH="$(cd ../FL-Byzantine-Library && pwd)${PYTHONPATH:+:$PYTHONPATH}"
for setting in iid_targeted noniid_targeted iid_untargeted noniid_untargeted; do
  python run_baseline_formal.py --condition "$setting" --seed 1 --device cuda --output-dir ./results/baselines || exit 1
done
python summarize_baseline_formal.py --input-dir ./results/baselines --seeds 1
```

In PowerShell, set `$env:PYTHONPATH = (Resolve-Path ../FL-Byzantine-Library).Path` and run the four conditions separately. The summary checks all six methods in each condition and writes `formal_summary.csv` and `formal_validation.txt`. Running a subset produces individual metrics, but cannot pass the full-panel validation.

The original comparison used a local port of [the public aggregation logic](https://github.com/CRYPTO-KU/FL-Byzantine-Library/blob/1a967b9a27abb605b739b8cf4a735036b088e910/aggregators/foundation.py). The release adapter imports the external provider, requests five synthetic updates for ten clients and computes the same coordinate-wise trimmed mean over the augmented set with trim count five. All original clients are counted as participants. Eight seeded tensor comparisons matched the archived aggregate exactly. FoundationFL's per-client internal scores are unavailable through this interface and left empty in new logs. The externally obtained source remains subject to its own distribution terms.

## Reference-dataset sensitivity

The study uses equal-size Dirichlet label-skew partitions with concentration 1.0, targeted label flipping, five selected updates, five local epochs per round and five seeds. The runner tests eleven distinct settings: the nominal shared reference condition plus two variations for each of five factors. The reference-size settings use nested subsets of a 3,000-sample pool. Each row of the summary averages rounds 21–30 within each seed, then averages the five seed values. All four metrics are percentages.

```bash
python run_d0_sensitivity.py --stage formal --factor all --epochs 30 --seeds 1 2 3 4 5 --device cuda --output-dir ./results/d0
python summarize_d0_sensitivity.py --input-dir ./results/d0
```

The table is written as `results/d0/d0_table.csv`. Use `--dry-run` on the first command to inspect each invocation. A diagnostic run can use `--stage preflight --epochs 1 --seeds 1 --local-steps 1` and a separate output directory.

## Component ablation

Run the sensitivity study first so that the five full-PRFL runs at 20:1 reference imbalance can also serve as paired controls here.

```bash
python run_component_ablation.py --stage formal --device cuda --d0-results ./results/d0 --output-dir ./results/ablation
```

The new runs use the same five seeds and 30 rounds. The variants compare full PRFL, averaging all participants, a naive reference update, averaging the selected updates in plaintext and a naive reference under 20:1 imbalance. The runner also imports the five matched full-PRFL imbalance controls from the sensitivity study. Outputs include `final_ablation_table.csv`, `per_run_summary.csv` and `validation_report.json`.

## Learning and protocol measurements

For training, PRFL evaluates a positive affine transform of squared distances and averages the selected floating-point updates in a single process. The plaintext-aggregation ablation checks selected sets and the numerical update from these learning paths. The implementation of the finite-field protocol and the measurements of cryptographic processing, communication and reconstruction are in the [protocol experiments](../protocol/).
