# Processed data

| File | Content |
|---|---|
| `provider_splits_seed42.csv` | every labelled provider with its label (`target`) and split: `train` (3,787), `validation` (811) or `test` (812). Train and validation together form the development pool (4,598 providers, 430 flagged); the test split is the held-out test set (76 flagged). |
| `experiment_metadata.json` | SHA-256 of `archive.zip` and the names of the 14 provider summaries. |
| `evaluation_providers.csv` | provider order of the prediction arrays in `results/*/predictions.npz`: the evaluation providers of each outer fold (`fold1` to `fold3`) and the test set (`test`), sorted by provider ID, with their labels. |

The notebooks read the first two files from `provider_fraud_label_budget_results.zip`
(`python src/prepare_kaggle_inputs.py` builds it). Folds and label budgets are not stored: they are rebuilt from the
split file with fixed seeds (3 stratified outer folds with seed 20261017, a 70/30 fitting/selection split per fold,
nested class-stratified label prefixes).
