# Raw data

The raw data are not stored in this repository. Download them from Kaggle:

**Healthcare Provider Fraud Detection Analysis**, https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis

```
kaggle datasets download -d rohitrox/healthcare-provider-fraud-detection-analysis
```

Rename the downloaded file to `archive.zip` if needed. Only the four training files are used:

| File | Content | SHA-256 |
|---|---|---|
| `Train-1542865627584.csv` | provider labels (`PotentialFraud`) | `09315a0e0c262ddfb91df15df76b196a80de2ff1001fad46b362b562df2e7e43` |
| `Train_Inpatientdata-1542865627584.csv` | inpatient claims | `395bc2d01a102bf44a26ba4b36c63e7086943eaf2d5d1489c776bf47d1613ac0` |
| `Train_Outpatientdata-1542865627584.csv` | outpatient claims | `f532ed7e25f50d6abf3ba89ceeb2a23e2a352792f90d086b13999a561fd23889` |
| `Train_Beneficiarydata-1542865627584.csv` | beneficiaries (chronic conditions, used for the extra claim inputs) | `1fb7fb14efeaae04b970bfeb3176cdf938c755748217377109081d6dae01ecfd` |

The SHA-256 of the whole `archive.zip` used in every run is
`44777f304bf8a93c3ef7ed2bfcb0a568950c30b85a24336f99abaaad8f646f87`. The notebooks stop if the label and claim files differ.

The labelled part has 5,410 providers (506 flagged) and 558,211 claims (40,474 inpatient, 517,737 outpatient).
The `Test*` files of the archive have no labels and are not used; the held-out test set of the paper is a split of
the labelled providers (`data/processed/provider_splits_seed42.csv`).
