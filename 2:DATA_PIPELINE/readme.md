# Data Pipeline | ML-Ready Data

A structured preprocessing pipeline built after EDA

## Dataset

**UCI Adult Income** — predicts whether a person earns `>50K/year`.

- 48,842 rows, 15 columns (after cleaning: ~45K rows)
- Mix of numeric and categorical features
- Missing values encoded as `?` in the raw CSV

Exploratory analysis is in [`notebooks/eda.ipynb`](notebooks/eda.ipynb).

## EDA Highlights

Key findings from the notebook that shaped the pipeline design:

| Finding                      | Detail                                                                                                                    |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Shape**              | 32,561 rows × 15 columns (raw)                                                                                           |
| **Missing values**     | Encoded as`?` in `workclass`, `occupation`, `native.country` — not NaN, so require explicit handling             |
| **Class imbalance**    | `<=50K` ≈ 75 %, `>50K` ≈ 25 % — worth noting for modelling                                                         |
| **Redundant features** | `education` duplicates `education.num`; `fnlwgt` is a census weight with no predictive signal → both dropped       |
| **Numeric skew**       | `capital.gain` and `capital.loss` are heavily zero-inflated; `StandardScaler` still applied for model compatibility |
| **Key correlates**     | `education.num`, `hours.per.week`, and `age` show the strongest separation between income classes                   |

## Preprocessing Steps

| Step              | What it does                                                           |
| ----------------- | ---------------------------------------------------------------------- |
| Drop duplicates   | Removes exact-duplicate rows, resets index                             |
| Drop columns      | Removes low-signal cols (`education`, `fnlwgt`)                    |
| Imputation        | Numeric → mean · Categorical → most frequent                        |
| Scaling           | `StandardScaler` on all numeric features                             |
| Ordinal encoding  | Label-integer encoding for ranked cats (`occupation`, `workclass`) |
| One-hot encoding  | Dummy columns for remaining nominal cats                               |
| Feature selection | `VarianceThreshold` then `SelectKBest` (optional)                  |

## Project Structure

```
├── main.py                  # Entry point
├── notebooks/
│   └── eda.ipynb            # Exploratory data analysis
├── data/
│   ├── raw/                 # Original CSV
│   └── processed/           # Pipeline output
└── src/
    ├── data_loader.py        # load_data / dump_data
    ├── preprocessing.py      # Individual transform functions +
    │                         # transformer_pipeline / run_transformer_pipeline
    └── pipelines.py          # Legacy step-by-step data_pipeline
```
