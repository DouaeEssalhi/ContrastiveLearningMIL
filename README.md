# No Signal, No Gain: contrastive pretraining for multiple instance learning in healthcare provider fraud

Douae Essalhi, Al Akhawayn University.

Each provider is a bag of claims with one label (potential fraud or not), so we study multiple instance learning
(MIL) on the Kaggle *Healthcare Provider Fraud Detection Analysis* data and ask whether contrastive pretraining on
unlabelled claims helps when labels are scarce. The short answer is no on the real claims: sorting providers by total
billing reaches AP 0.686, a logistic regression on four provider totals 0.695, and MIL reading every claim 0.694.
Three positive controls with planted claim patterns show when the answer changes.

## Experiments

The prefixes follow the order of the results in the paper (`documentation/paper/No_Signal_No_Gain_IEEE.docx`); the Paper column gives its sections. Every experiment uses the same
raw data and processed split files. No experiment uses an LLM, so there are no prompt templates (`prompts/README.md`).

| Experiment | Paper | Notebook | Data | Prompts | Results |
|---|---|---|---|---|---|
| exp01: cross-validation of all models and the six pretraining methods (v10) | IV-A to IV-C | [`notebooks/exp01_cross_validation.ipynb`](notebooks/exp01_cross_validation.ipynb) | [raw](data/raw/README.md), [processed](data/processed/) | none | [`results/exp01_cross_validation/`](results/exp01_cross_validation/) |
| exp02: held-out test set, scored once (v12) | IV-C | [`notebooks/exp02_test_set.ipynb`](notebooks/exp02_test_set.ipynb) | raw, processed | none | [`results/exp02_test_set/`](results/exp02_test_set/) |
| exp03: epoch-based recipe with billing-aware MIL (v6) | IV-D | [`notebooks/exp03_epoch_recipe_billing_aware.ipynb`](notebooks/exp03_epoch_recipe_billing_aware.ipynb) | raw, processed | none | [`results/exp03_epoch_recipe_billing_aware/`](results/exp03_epoch_recipe_billing_aware/) |
| exp04: positive control, planted claim pattern (v13) | III-F, IV-E | [`notebooks/exp04_positive_control.ipynb`](notebooks/exp04_positive_control.ipynb) | raw, processed | none | [`results/exp04_positive_control/`](results/exp04_positive_control/) |
| exp05: noisy positive control (v14) | III-F, IV-E | [`notebooks/exp05_noisy_control.ipynb`](notebooks/exp05_noisy_control.ipynb) | raw, processed | none | [`results/exp05_noisy_control/`](results/exp05_noisy_control/) |
| exp06: pattern hidden in a combination of claim fields (v15) | III-F, IV-E | [`notebooks/exp06_hidden_pattern_control.ipynb`](notebooks/exp06_hidden_pattern_control.ipynb) | raw, processed | none | [`results/exp06_hidden_pattern_control/`](results/exp06_hidden_pattern_control/) |

The version in brackets (v6, v10, ...) is the internal run name; it appears in the output file names and in some
code comments. `notebooks/development/` holds eleven earlier notebooks (baselines, pilots and diagnostics) that
shaped the final protocol. They are kept for transparency and are not part of the reported results.

## Main results

- **exp01:** across 48 comparisons (6 methods × cold/warm start × 4 label budgets), pretraining was equivalent to no
  pretraining in 47 (margin ±0.02 AP) and a loss in one. MIL did not beat the logistic model on four provider totals.
- **exp02:** on the 812 held-out providers no pretraining comparison gained 0.02 AP.
- **exp03:** with 40 epochs, small label budgets get few updates; the logistic model trained that way reaches 0.451 AP
  at 10% of labels against 0.684 when fitted to convergence, which is why exp01 uses a step-based schedule.
- **exp04:** with one planted claim per flagged provider (median), MIL gains 0.086 AP; at the highest rate it reaches 0.975.
- **exp05:** MIL's gain falls as honest providers share the pattern and vanishes when every provider has it.
- **exp06:** with all labels MIL finds the hidden pattern (+0.24 AP); with 10% of labels it stays 0.12 to 0.19 AP
  below a reference told where to look, and pretraining closes at most 11% of that gap.

## Repository layout

```
data/            raw data instructions (data/raw) and the split, metadata and provider-order files (data/processed)
notebooks/       exp01..exp06, plus development/ (earlier runs)
src/fraudmil/    the code shared by the notebooks, as an importable package
results/         one folder per experiment: summaries, figures, per-run records and predictions
documentation/   paper (IEEE conference version in Word and PDF), extended report (LaTeX, PDF, Word) and presentation (PowerPoint)
```

## How to reproduce

The runs were made on Kaggle Notebooks: exp01, exp02 and exp04 to exp06 on CPU only (1 to 5 hours each), exp03 on a
GPU. To run one:

1. Download `archive.zip` from Kaggle (see [`data/raw/README.md`](data/raw/README.md)).
2. Build the second input: `python src/prepare_kaggle_inputs.py --archive path/to/archive.zip`. It checks the data hash
   and writes `provider_fraud_label_budget_results.zip` from `data/processed/`.
3. Put both zips in a private Kaggle Dataset, attach it to the notebook and use *Save Version → Save & Run All*.
   The notebooks also run elsewhere if the two zips are in the working directory.

The notebooks are self-contained so that each runs alone on Kaggle. `src/fraudmil/` holds the same code as a package
(`pip install -r requirements.txt`, then `PYTHONPATH=src`); see [`src/README.md`](src/README.md).
