# Bank fraud detection

Which card payments should a bank review first? This project compares seven approaches on real card transactions, picks one with a rule written in advance, and measures it once on the most recent data.

## Main result

**{{selected}} is selected.** On the test period it raises {{test.selected.alerts}} alerts, {{test.selected.tp}} of them real frauds, out of {{split.test.frauds}} frauds in {{split.test.rows:,}} transactions. It detects {{test.selected.fraud_amount_detected:.0%}} of the fraudulent amount and lowers the total cost by {{test.saving_vs_dummy:.0%}} compared with no detection.

LightGBM was slightly ahead on validation, but the difference is within the margin of error. When a simple model cannot be told apart from a complex one, the simple one is easier to explain, validate and monitor.

## Benchmark on the test set

{{table.test.short}}

Models are sorted by validation PR-AUC. Total cost = missed fraud amounts + {{settings.business.review_cost}} per alert reviewed (an assumption that can be changed). "Recall top 100" is the share of frauds found among the 100 most suspicious transactions.

![Precision-recall curves](reports/figures/pr_curves.png)

**Full reasoning, error analysis and explanations: [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md)**

## Approach

1. Check the file and remove exact duplicates.
2. Split by time: 60% train, 20% validation, 20% test.
3. Tune each model with the same search budget, inside the training period.
4. On validation, choose the model with PR-AUC and bootstrap intervals, then the alert threshold with the lowest cost.
5. Score the test set once.
6. Explain the model with SHAP and study its errors.

## Installation

Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the [dataset from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/raw/creditcard.csv`. Then:

```bash
python main.py    # trains everything, then writes reports/, the figures and the documents
pytest            # works without the Kaggle file
```

Assumptions, search spaces and the random seed are in `config/settings.yaml`. `README.md` and `docs/MODEL_SELECTION.md` are generated from `docs/templates/`: edit the templates, not the generated files. Only the measured times change from one run to the next.

## Limits

- Two days of data from 2013, with {{split.test.frauds}} frauds in the test set: the confidence intervals are wide.
- Features are anonymised, so alerts cannot be explained in business terms.
- The score of the selected model ranks transactions well but is not a reliable probability.
- This is a study, not a production system. It would need recent data, independent validation, drift monitoring and human review of alerts.

## Data source and licence

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning Group, Université Libre de Bruxelles, published on Kaggle under the Open Database License (ODbL) for the database and the Database Contents License (DbCL) for its contents. The file is not included in this repository.

Reference: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM, 2015.
