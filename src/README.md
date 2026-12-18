# src

`fraudmil/` is the code that every experiment notebook shares, split into modules. The notebooks contain the same
code inline so that each one runs alone on Kaggle; the package is there to read, reuse or test it outside a notebook.

| Module | Content |
|---|---|
| `inputs.py` | shared imports; finding `archive.zip` and the split zip, zipped or extracted |
| `config.py` | settings of the main study (folds, budgets, seeds, encoder arms, training schedule, tuning grids); `OUT` is the output folder |
| `data.py` | reading the claims, the 9 claim inputs, the 7 extra inputs, the 14 provider summaries and the 4 scalars; outer folds, selection split and nested label budgets |
| `model.py` | the MIL network in NumPy (encoder, sum/max/attention pooling, head), Adam, cold and warm starts, training with step-based early stopping, frozen embeddings for probes |
| `pretraining.py` | the six contrastive pretraining methods (views, projection head, NT-Xent loss) |
| `jobs.py` | pretraining, fine-tuning, probes, tuned models, XGBoost and baselines for one training pool, run in worker processes |
| `checks.py` | implementation checks run before training (gradients against finite differences, determinism, warm start, ...) |
| `bootstrap.py` | paired stratified bootstrap used in the analyses |
| `plant_positive.py`, `plant_noisy.py`, `plant_hidden.py` | the planted patterns of experiments 4, 5 and 6, their checks, and the rule-aware reference of experiment 6 |

`prepare_kaggle_inputs.py` builds the second notebook input from `data/processed/`.

Example:

```python
import sys; sys.path.insert(0, 'src')
from fraudmil.inputs import locate
from fraudmil.data import load_data, load_claim_extras
from fraudmil.checks import implementation_checks

data_src = locate('archive.zip', ['Train-', 'Train_Inpatientdata', 'Train_Outpatientdata', 'Train_Beneficiarydata'])
base_src = locate('provider_fraud_label_budget_results.zip', ['experiment_metadata.json', 'provider_splits_seed42.csv'])
data = load_data(data_src, base_src)          # checks the data hashes and builds folds and budgets
extras = load_claim_extras(data_src, data['dev'].Provider.tolist(), data['features'])
implementation_checks(data, extras, data['folds'][0])   # writes run/implementation_checks.json
```

`locate` looks in `/kaggle/input`, `/content` and the working directory. XGBoost is only needed for the XGBoost jobs.
