# Bank fraud detection

Which card payments should a bank review first? This project compares seven approaches on real card transactions, picks one with a rule written in advance, and measures it once on the most recent data.

## Main result

**Logistic regression is selected.** On the test period it raises 54 alerts, 52 of them real frauds, out of 74 frauds in 56,746 transactions. It detects 65% of the fraudulent amount and lowers the total cost by 62% compared with no detection.

LightGBM was slightly ahead on validation, but the difference is within the margin of error. When a simple model cannot be told apart from a complex one, the simple one is easier to explain, validate and monitor.

## Benchmark on the test set

<!-- table: test.short -->
| Model | PR-AUC | 95% interval | Precision | Recall | Recall top 100 | Total cost |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.788 | 0.691 to 0.870 | 0.963 | 0.703 | 0.784 | 2,955 |
| LightGBM + SMOTE | 0.795 | 0.705 to 0.876 | 0.945 | 0.703 | 0.784 | 2,999 |
| XGBoost | 0.796 | 0.703 to 0.875 | 0.964 | 0.716 | 0.784 | 2,924 |
| Logistic regression + undersampling | 0.805 | 0.714 to 0.883 | 0.946 | 0.716 | 0.784 | 2,960 |
| **Logistic regression** | 0.809 | 0.719 to 0.886 | 0.963 | 0.703 | 0.784 | 2,959 |
| LightGBM + class weights | 0.788 | 0.691 to 0.869 | 0.932 | 0.743 | 0.784 | 2,934 |
| Random Forest | 0.777 | 0.681 to 0.861 | 0.704 | 0.770 | 0.784 | 2,844 |
| LightGBM + undersampling | 0.762 | 0.663 to 0.846 | 0.391 | 0.797 | 0.770 | 3,383 |
| Logistic regression + SMOTE | 0.747 | 0.646 to 0.835 | 0.785 | 0.689 | 0.770 | 4,326 |
| Logistic regression + class weights | 0.677 | 0.565 to 0.794 | 0.722 | 0.703 | 0.743 | 4,359 |
| Isolation Forest | 0.087 | 0.060 to 0.125 | 0.067 | 0.716 | 0.162 | 6,773 |
| Amount rule | 0.001 | 0.001 to 0.003 | 0.004 | 0.014 | 0.000 | 7,603 |
| Dummy | 0.001 | 0.001 to 0.002 | 0.000 | 0.000 | 0.000 | 7,728 |
<!-- end -->

Models are sorted by validation PR-AUC. Total cost = missed fraud amounts + 5 per alert reviewed (an assumption that can be changed). "Recall top 100" is the share of frauds found among the 100 most suspicious transactions.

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
python main.py    # trains everything, then writes reports/ and refreshes the tables
pytest            # works without the Kaggle file
```

Assumptions, search spaces and the random seed are in `config/settings.yaml`. The tables of `README.md` and `docs/MODEL_SELECTION.md` are refreshed at each run. If a change in the settings moves the results, `pytest` lists the sentences to update. Only the measured times change from one run to the next.

## Limits

- Two days of data from 2013, with 74 frauds in the test set: the confidence intervals are wide.
- Features are anonymised, so alerts cannot be explained in business terms.
- The score of the selected model ranks transactions well but is not a reliable probability.
- This is a study, not a production system. It would need recent data, independent validation, drift monitoring and human review of alerts.

## Data source and licence

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning Group, Université Libre de Bruxelles, published on Kaggle under the Open Database License (ODbL) for the database and the Database Contents License (DbCL) for its contents. The file is not included in this repository.

Reference: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM, 2015.
