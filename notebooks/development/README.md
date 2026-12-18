# Development notebooks

Earlier runs, in the order they were made (October to November 2026). They used Google Colab or Kaggle, PyTorch and
an epoch-based schedule, and evaluated on a fixed validation split or on the outer folds. They shaped the final
protocol (provider split, nested label budgets, pooling choice, the four provider scalars, the step-based schedule) but
are not part of the reported results; the paper lists the settings changed after these runs (Section 4.4).

| Notebook | What it tested |
|---|---|
| `dev01_baseline_xgboost` | first XGBoost baseline; saves the provider split |
| `dev02_xgboost_label_budgets` | XGBoost at 10%, 25%, 50% and 100% of labels |
| `dev03_attention_mil` | first attention-MIL baseline |
| `dev04_mil_vs_aggregates` | claim-only MIL, aggregate MLP, MIL plus aggregates |
| `dev05_neural_label_budgets` | aggregate MLP and hybrid MIL at four label budgets |
| `dev06_claim_count` | whether a claim-count input closes the MIL gap |
| `dev07_clinical_codes` | diagnosis and procedure code embeddings |
| `dev08_contrastive_pilot` | first claim-level and bag-level pretraining pilot |
| `dev09_pooling_tuned_xgboost` | mean, max and attention pooling and tuned XGBoost with nested folds |
| `dev10_four_label_budgets` | the same comparison at four label budgets |
| `dev11_contrastive_pretraining_v5` | contrastive pretraining with the epoch-based recipe; its encoders are reused by exp03 |
