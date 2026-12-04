# Stage 5: Hiral's evaluation and graph ablations

This study compares the team's two-layer GCN with a parameter-matched feature-only
MLP, removal of self-loops, removal of adjacency normalization, and removal of
20% of unique undirected edge pairs. Edge removal happens before normalization;
the same reduced graph is used in training and evaluation. Isolated nodes get
zero inverse degree when self-loops are absent.

All main comparisons use hidden size 24, dropout 0.4, Adam learning rate 0.012,
weight decay 0.0004, at most 200 epochs, and patience 30. Restore minimum
validation-loss weights and evaluate test labels only afterward. Seeds 42–46
vary both splits and model initialization; edge seeds are split seed + 10000.
Each configuration shares splits and model initialization with its paired baseline.
These are transductive experiments: all node features and graph edges are visible,
but only training labels contribute to gradients. Balanced test splits do not
represent the original class prevalence. Five paired settings are descriptive
replicates, not evidence of statistical significance.

Run from the repository root using the existing `.venv` (torch, numpy, scipy,
scikit-learn, matplotlib). CPU execution uses two threads by default.

```sh
.venv/bin/python -m unittest discover -s tests -p test_stage5_ablation.py
.venv/bin/python script/stage_5_script/run_ablation.py --seeds 42 --epochs 2 --output /tmp/stage5-ablation-smoke
# Reproduce the team's final-epoch baseline separately:
.venv/bin/python script/stage_5_script/run_ablation.py --variants baseline --seeds 42 --selection final --output result/stage_5_result/hiral_ablation/reproduction
# Full study: 5 variants x 5 seeds x 3 datasets = 75 runs
.venv/bin/python script/stage_5_script/run_ablation.py
.venv/bin/python script/stage_5_script/summarize_ablation.py result/stage_5_result/hiral_ablation/main_v2
```

Each run saves its configuration, environment, exact split indices, graph counts,
training/validation history, predictions, per-class report, confusion matrix, and
selected model checkpoint. Re-running reuses matching configurations and rejects
configuration mismatches. Numerical failures are recorded, not silently retuned.
Use a new output directory when changing the protocol or implementation. Historical
team outputs are preserved. Summaries report sample standard deviations and mean
paired metric differences from baseline; figures use predetermined seed 42.
The main validation-selected baseline can differ from the team's final-epoch result.

Protocol v2 preserves repeated link weights and existing self-loops exactly as
the team loader does. Preliminary v1 runs that deduplicated links were moved to
/tmp/stage5-ablation-discarded-v1 and are excluded from the report.
