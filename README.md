# PRFL

Experiment code and measurements for *PRFL: Privacy-Preserving and Resilient Federated Learning on IoT Devices Against Poisoning Attacks*.

PRFL uses a server-side reference update to rank encrypted client updates by their squared Euclidean distance. The server selects the closest $k$ updates and recovers their sum with help from a threshold of selected clients. Use the learning experiments to measure the effect of reference-guided selection on model accuracy. Use the protocol benchmark to check ranking and recovery on the same fixed-point inputs and to measure their cost.

## Start with the recorded results

From a checkout of this repository, run:

```sh
python results/check_results.py
python protocol/summarize.py --measurements protocol/measurements.csv --check protocol/paper_summary.csv
```

Both checks use only the Python standard library. The first recomputes the learning summaries from 3,270 round entries across 109 study records. Five ablation controls reuse runs from the reference-data study. It also checks the accuracy differences printed in the two historical four-dataset tables using their reported values. The second recomputes the efficiency tables from 30 full-protocol measurements and 10 component-control measurements.

## Run an experiment

| Question | Entry point |
| --- | --- |
| How do the learning results change with the aggregation rule, reference data or ablated component? | [MNIST experiments, environment and commands](learning/README.md) |
| Does the protected ranking match the cleartext ordering, and does threshold reconstruction recover the selected sum? | [Protocol benchmark, workload and checks](protocol/README.md) |
| Which runs and metrics support each manuscript table? | [Data dictionary and reproduction scope](results/README.md) |

To run a small protocol round from the repository root in a clean Python environment:

```sh
python -m pip install -r protocol/requirements.txt
python protocol/benchmark.py round
```

The learning experiments run in a local PyTorch simulation. The protocol benchmark exercises the cryptographic operations on synthetic fixed-point inputs and accounts for serialized messages. The benchmark reports local elapsed times and message sizes. Latency over a deployed IoT network would require a network experiment.

## Manuscript coverage

| Manuscript result | Available here |
| --- | --- |
| Table 1 and Appendix Table B.1 | Reported FedAVG and PRFL accuracies for MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100. The original run configurations, seeds and outputs could not be matched to these table entries. |
| Figs. 3–7 and Appendix Figs. B.1–B.2 | The original figure series and client-selection sweeps have no verified run mapping in this release. |
| Table 2(a) | Controlled MNIST comparison, one seed per condition. Results cover six methods, two partitions and two poisoning settings. The learning guide documents the external FoundationFL dependency. |
| Table 2(b) | Comparison with values reported in other publications. Consult the cited papers for their implementations and settings. |
| Tables 3–6 | Dimension and client-count sweeps, computation and communication, including offline preprocessing. The component controls and their scope are described in the protocol guide. |
| Table 7 | Sensitivity to reference size, label noise, imbalance, missing classes and input shift. Eleven conditions with five seeds each. |
| Table 8 | Six component and reference conditions with five seeds each. |

## Citation and license

GitHub's **Cite this repository** menu exports the [software citation](CITATION.cff). The project's original software is available under the [MIT License](LICENSE). External packages, datasets and separately obtained baseline implementations retain their own terms.
