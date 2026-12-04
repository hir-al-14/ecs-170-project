# Graph ablation results

All 75 runs completed on CPU. Values below are test accuracy (%) as mean ± sample standard deviation over seeds 42–46. Each seed varies both the split and training randomness. All models use the same validation-based checkpoint selection.

| Configuration | Cora | Citeseer | Pubmed |
|---|---:|---:|---:|
| baseline | 80.78 ± 1.23 | 61.95 ± 2.16 | 78.83 ± 5.07 |
| mlp | 54.90 ± 1.40 | 49.50 ± 0.85 | 71.27 ± 3.76 |
| no_self_loops | 80.53 ± 0.58 | 60.13 ± 1.19 | 74.20 ± 4.70 |
| no_normalization | 76.86 ± 0.71 | 49.38 ± 7.78 | 75.80 ± 3.70 |
| drop_edges_20 | 79.09 ± 0.91 | 61.03 ± 1.35 | 78.07 ± 5.42 |

## Interpretation

- GCN improves mean accuracy over the parameter-matched MLP by 25.89 percentage points on Cora, 12.45 on Citeseer, and 7.57 on Pubmed.
- Removing normalization lowers mean accuracy on every dataset. Citeseer also shows much greater variation without normalization.
- Removing self-loops has little mean effect on Cora, but lowers mean Pubmed accuracy by 4.63 percentage points.
- Removing 20% of undirected edge pairs gives modest mean losses: 1.70 points on Cora, 0.92 on Citeseer, and 0.77 on Pubmed. These effects are descriptive; five seeds do not establish statistical significance.
- Pubmed performance varies substantially across settings. Its seed-42 score alone overstates the five-setting average.

## Validation and limitations

The final-epoch seed-42 reproduction matches the team accuracies: Cora 79.81%, Citeseer 62.00%, Pubmed 83.50%. Main-study baseline results differ because validation selects the checkpoint.

Verified all 75 runs completed, paired configurations share exact split indices, partitions do not overlap, and selected epochs minimize recorded validation loss. Baseline graph operators match the team loader on all datasets. Unit tests cover weighted/repeated links, normalization, isolated nodes, symmetric reproducible edge removal, and identity-GCN/MLP equivalence.

The study uses balanced test samples, small validation sets (10 nodes per class), one training seed per split, fixed hyperparameters across graph variants, and transductive access to all features and edges. Results quantify component effects under this training setup, not the best independently tuned performance of each model. Split and initialization variability cannot be separated here.

Exact values, macro F1, and paired differences are in main_v2/summary.csv. Per-run JSON files include per-class precision/recall/F1, confusion matrices, predictions, splits, and histories. Labels correspond to sorted label strings in each dataset node file. Figures use the predetermined seed 42.

The first implementation deduplicated edge weights; it was rejected during verification. Those preliminary runs were moved to /tmp/stage5-ablation-discarded-v1 and are excluded from these results. Protocol v2 preserves the team loader’s repeated-link weights and original self-loops.
