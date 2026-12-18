# Results

One folder per experiment, copied from the output archive of its Kaggle run. Experiments 1, 2 and 4 to 6 share one
layout:

| Path | Content |
|---|---|
| `results/` | summary tables (CSV), figures (PNG) and the verdicts on the predictions written before training (`prediction_verdicts.json`, or `hypothesis_verdicts.json` for the test set) |
| `preregistration.json` | the predictions, saved before any training of that run |
| `protocol.json`, `environment.json` | full configuration and package versions |
| `implementation_checks.json` | the checks run before training |
| `fold_label_counts.csv` / `label_counts.csv` | providers and fraud cases in every fitting, selection and evaluation set |
| `runs/<split>/<kind>/<run>.json` | one record per trained model: AP on the evaluation providers, selection AP, selected step, steps run. `kind` is `finetune`, `probe`, `tuned` or `baseline` |
| `predictions.npz` | the scores of every run, keyed `<split>/<kind>/<run>` like the JSON records, stored as float32 |
| `encoders/` | pretrained encoder weights (`.npz`), loss histories and pretraining records |
| `plant_*.csv`, `plant_checks.json` | experiments 4 to 6: what was planted and the checks on the planted data |

`<split>` is `fold1` to `fold3` (cross-validation), `test` (experiment 2), or a planting level and a fold, such as
`p005_fold2` (rate 5%), `q033_fold1` (q = 1/3) or `s050_fold3` (strength 1/2). The scores of a split are in the order
of `data/processed/evaluation_providers.csv` for its fold (or `test`), so any metric can be recomputed:

```python
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
P = np.load('results/exp01_cross_validation/predictions.npz')
order = pd.read_csv('data/processed/evaluation_providers.csv')
y = order[order.split == 'fold1'].target.to_numpy()
average_precision_score(y, P['fold1/finetune/bag_contrast__attention_count__cold__b010__s42'])  # 0.5847
```

Experiment 1 also has `additional/pretraining_effects_roc_auc.csv`: the 48 pretraining comparisons in ROC-AUC, computed
afterwards from the same predictions.

Experiment 3 (`exp03_epoch_recipe_billing_aware/`) has the layout of the older PyTorch notebooks: summary CSVs at the
top, per-run records and training histories in `b010/` to `b100/` (label budget) and `fold1/` to `fold3/` (pretraining
records), and all evaluation scores in `billing_aware_predictions.csv.gz`. Its model weights are not included.
