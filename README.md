# Bank Fraud Detection — machine learning benchmark and model selection

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-33%20passed-brightgreen)
![Models](https://img.shields.io/badge/approaches-7%20compared-orange)

Which card payments should a bank **review first**? This project compares seven approaches on 284,807
real card transactions, picks one with a rule written in advance, and measures it once on the most
recent data.

Three things make the problem difficult:

| Difficulty | How the project handles it |
|---|---|
| **Fraud is very rare** (0.13% of the test set) | PR-AUC instead of accuracy, four imbalance strategies compared |
| **Errors do not cost the same** | Alert threshold chosen by cost: missed amounts plus review time |
| **Few frauds to compare models** | Bootstrap intervals, and the simplest model wins when the gap is not clear |

> A model that never raises an alert is 99.87% accurate here, and finds no fraud. The point of this
> project is as much the evaluation as the model.

---

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Main result](#main-result)
- [Benchmark on the test set](#benchmark-on-the-test-set)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Design choices and limits](#design-choices-and-limits)
- [Documentation](#documentation)
- [Data source and licence](#data-source-and-licence)

## What it does

- **Data checks**: verifies the file, removes exact duplicates and splits the data by time (60 / 20 / 20).
- **Two baselines**: a dummy model and a simple rule on the amount.
- **Five models**: logistic regression, Random Forest, XGBoost, LightGBM and Isolation Forest, tuned
  with the same search budget.
- **Four imbalance strategies**: none, class weights, undersampling and SMOTE.
- **Business metrics**: total cost, share of the fraudulent amount found, results on the 100 most
  suspicious transactions.
- **Explainability**: SHAP values and an analysis of the missed frauds.

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/alexisgardy8-design/bank-fraud-detection.git
cd bank-fraud-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the [dataset from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place
it at `data/raw/creditcard.csv`. Then:

```bash
python main.py    # trains everything, writes reports/ and refreshes the tables
pytest            # 33 tests, works without the Kaggle file
```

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

Models are sorted by validation PR-AUC. Total cost = missed fraud amounts + 5 per alert reviewed (an
assumption that can be changed). "Recall top 100" is the share of frauds found among the 100 most
suspicious transactions.

![Precision-recall curves](reports/figures/pr_curves.png)

## Architecture

```mermaid
flowchart LR
    A[creditcard.csv] --> B[Checks and<br/>duplicate removal]
    B --> C[Split by time]
    C --> T[Train 60%] --> M[Tuning:<br/>7 approaches,<br/>4 imbalance strategies]
    C --> V[Validation 20%]
    M --> S[Choice of model<br/>and threshold]
    V --> S
    S --> E[Final measure]
    C --> X[Test 20%<br/>used once] --> E
    E --> R[Tables, figures,<br/>SHAP, error analysis]
```

## Project structure

```text
config/settings.yaml     seed, split, costs, search spaces
src/
├── data.py              loading, checks, split by time
├── features.py          model inputs
├── models.py            models, imbalance strategies, tuning
├── evaluate.py          metrics, costs, thresholds, bootstrap
├── explain.py           SHAP and error analysis
└── report.py            tables and figures
main.py                  runs everything
notebooks/               data exploration
reports/                 generated results and figures
docs/MODEL_SELECTION.md  full reasoning behind the choice
tests/                   33 tests, including the numbers quoted in the documents
```

## Design choices and limits

Choices a reviewer is likely to ask about:

- **Split by time, not at random.** The model learns from the past and is judged on what comes next.
- **Resampling inside the pipeline.** SMOTE and undersampling never touch validation or test data.
- **Selection rule written before the results.** Models whose gap is not clear are treated as equal.
- **Old and short data.** Two days from 2013, with 74 frauds in the test set: the confidence intervals are wide.
- **Anonymised features.** Alerts cannot be explained in business terms.
- **A ranking, not a probability.** The score of the selected model orders transactions well but is not
  a reliable probability.
- **A study, not a production system.** It would need recent data, independent validation, drift
  monitoring and human review of alerts.

## Documentation

| Document | Content |
|---|---|
| [Model selection](docs/MODEL_SELECTION.md) | Protocol, each approach, benchmark, error analysis, explainability, conclusion |
| [Exploration notebook](notebooks/01_exploration.ipynb) | Volumes, frauds and amounts over the two days |
| [Metrics](reports/metrics.csv) | All results, on validation and test |

## Data source and licence

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning
Group, Université Libre de Bruxelles, published on Kaggle under the Open Database License (ODbL) for the
database and the Database Contents License (DbCL) for its contents. The file is not included in this
repository.

Reference: A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, *Calibrating Probability with
Undersampling for Unbalanced Classification*, IEEE CIDM, 2015.

---

*Personal project by Alexis Gardy. Not affiliated with any financial institution.*
