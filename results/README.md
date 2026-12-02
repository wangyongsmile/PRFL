# Learning results

Run `python results/check_results.py` from the repository root to recompute the summary CSVs and check the historical accuracy arithmetic.

| File | Contents | Units |
| --- | --- | --- |
| [baselines.csv](baselines.csv) | Table 2(a). Each condition combines a partition, attack and aggregation method. One seed per condition. | Percent |
| [d0.csv](d0.csv) | Table 7. Eleven reference-data conditions. Five seeds per condition. | Percent |
| [ablation.csv](ablation.csv) | Table 8. Six settings involving the full method, filtering, the reference estimator or selective aggregation. Five seeds per condition. | Percent |
| [mnist_round_metrics.csv](mnist_round_metrics.csv) | Per-round measurements from the runs used in the three summaries. Each row is identified by study, condition, seed and round. | Rates in [0, 1] and integer client counts |
| [historical_accuracy.csv](historical_accuracy.csv) | Table 1 and Appendix Table B.1. Values transcribed from the manuscript. | Accuracy in percent, gain in percentage points |

## Aggregation and metrics

Each controlled MNIST run has 30 rounds. For each seed, the reported value is the unweighted average over rounds 21 through 30, multiplied by 100. The table then averages these seed-level values. Columns ending in `_sd_across_seeds` give the sample standard deviation of seed means and are empty for single-seed results. CSVs retain greater numerical precision than the manuscript. The five ablation records for `full_prfl_imbalance20` reuse the corresponding `imb20` reference-data controls. Both study labels are kept so each table can be reconstructed independently.

- **Acc** is the fraction of test examples classified correctly.
- **ASR** counts predictions matching the attack's target-label mapping in the targeted MNIST experiments. For sign flipping it counts misclassifications. The historical accuracy tables have no ASR column.
- **BRR** is the fraction of participating benign clients excluded by selection. **MAR** is the fraction of participating malicious clients admitted. For rules that aggregate all client inputs, these counts describe participation and admission. Use Acc and ASR for the utility comparison across aggregation rules in Table 2(a).

For example, the `full_prfl` ablation condition averages to 98.4528% accuracy and 0.2406% targeted ASR across five seeds. The data include all 30 rounds so the ten-round reporting window can be checked independently. The historical four-dataset comparison has no verified per-round trace in this release. Its accuracy delta is calculated as PRFL accuracy minus FedAVG accuracy.
