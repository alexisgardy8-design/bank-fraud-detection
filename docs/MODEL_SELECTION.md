# Model selection

How the fraud detection model was chosen, and what it can and cannot do. The numbers come from the files in `reports/`, which `python main.py` generates. The tables are refreshed at each run, and a test checks the numbers in the text.

## 1. Problem and data

A bank wants to flag fraudulent card payments so that a team can review them. Missing a fraud costs its amount. Raising an alert costs review time. The model has to rank transactions so that the review time goes to the right ones.

The data is the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (Machine Learning Group, ULB): two days of European card payments in September 2013. It contains `Time`, `Amount`, the label `Class` and 28 anonymised PCA components, `V1` to `V28`.

**Checks at import.** The file has 284,807 rows, 492 frauds and no missing value. 1,081 exact duplicates were removed, including 19 frauds, which leaves 283,726 rows and 473 frauds. Keeping them would count the same observation several times and could place copies on both sides of a split. Some may be genuine repeated payments: the file has no transaction id to tell.

**Features.** The models receive `V1` to `V28` and `log(1 + Amount)`, because amounts are very skewed. `Time` is only used to split the data: two days are not enough to learn a daily pattern.

## 2. Evaluation protocol, and why PR-AUC

**Split by time.** The model is trained on the past and judged on what comes next, as it would be in a bank.

<!-- table: splits -->
| Part | Transactions | Frauds | Fraud rate | Fraud amount | From hour | To hour |
| --- | --- | --- | --- | --- | --- | --- |
| train | 170,235 | 342 | 0.201% | 38,633 | 0.0 | 33.4 |
| validation | 56,745 | 57 | 0.100% | 12,231 | 33.4 | 40.3 |
| test | 56,746 | 74 | 0.130% | 7,728 | 40.3 | 48.0 |
<!-- end -->

**Rules followed**

1. Hyperparameters are tuned inside the training period, with 3 expanding-window folds and 12 random configurations for every model. Each fold trains on the past and is scored on the period just after.
2. Scaling and resampling are part of the pipeline, so they are fitted again on the training side of each fold. Validation and test data are never resampled.
3. The model and its threshold are chosen on validation only.
4. The test set is scored once, after the choice is written to `reports/selection.json`. All models are scored in that single pass, for comparison only.
5. The final model is not retrained on validation data, so that the threshold still matches the model it was chosen for.

**Selection rule, written before the results.** Start from the best PR-AUC on validation. Compare it with every other model using a paired bootstrap (2,000 draws). If the 95% interval of the gap contains zero, the two models cannot be told apart. Among the models that cannot be told apart from the best, keep the simplest.

**Why PR-AUC.** Frauds are 0.13% of the test set. PR-AUC (average precision) looks at the quality of the alerts: of the transactions flagged, how many are frauds, and how many frauds are found. A random score gets a PR-AUC equal to the fraud rate. ROC-AUC is reported too, but it is flattering here, because its false positive rate is divided by a huge number of legitimate transactions.

**Why not accuracy.** The dummy model never raises an alert and finds no fraud. Its test accuracy is 99.87%.

**Business cost.** Total cost = amount of missed frauds + 5 per alert reviewed. The review cost is an assumption, set in `config/settings.yaml` and varied in section 8. The threshold is the one with the lowest cost on validation. Costs are in the currency of the `Amount` column.

## 3. Approaches tested

All models in this section are trained without imbalance treatment, so that they are compared on equal terms.

### Dummy

**Principle.** Gives every transaction the same score, the fraud rate of the training period. It never raises an alert.

**Why test it.** It shows the cost of doing nothing and how misleading accuracy is.

**Settings.** None to tune.

**Results.** PR-AUC 0.001 on validation, 0.001 on test. Total cost on test: 7,728.

**Strengths.** None, it is a floor.

**Weaknesses.** Finds no fraud.

**Decision.** Rejected. Reference only.

### Amount rule

**Principle.** Ranks transactions by amount, the largest first. Everything above a threshold is an alert.

**Why test it.** A simple rule is what a bank could apply without any model.

**Settings.** None to tune.

**Results.** PR-AUC 0.002 on validation, 0.001 on test. Total cost on test: 7,603.

**Strengths.** Immediate to understand and to apply.

**Weaknesses.** Many frauds are for very small amounts, so the rule looks in the wrong place. On test it raises 275 false alerts for 1 fraud caught.

**Decision.** Rejected. Reference only.

### Logistic regression

**Principle.** Adds up the features with one weight each and turns the total into a score between 0 and 1. A penalty keeps the weights small.

**Why test it.** It is the usual standard in banking risk: fast, stable and easy to audit.

**Settings.** `C=0.0003`. Cross-validated PR-AUC: 0.763.

**Results.** PR-AUC 0.771 on validation, 0.809 on test. Total cost on test: 2,959.

**Strengths.** Cannot be told apart from the best model on validation. It trains in under a second and one weight per feature describes it completely.

**Weaknesses.** It only sees additive effects. Its probabilities are far too low (see the calibration part of section 5), because the search chose a strong penalty. The score is good for ranking, not for reading as a probability.

**Decision.** **Selected.** It is the simplest model among those that cannot be told apart from the best.

### Random Forest

**Principle.** Trains many decision trees on random parts of the data and averages their votes. Averaging makes the result more stable than a single tree.

**Why test it.** It captures interactions between features with little preparation.

**Settings.** `min_samples_leaf=3`, `max_samples=0.3`, `max_features=0.2`, `max_depth=None`. Cross-validated PR-AUC: 0.766.

**Results.** PR-AUC 0.762 on validation, 0.777 on test. Total cost on test: 2,844.

**Strengths.** Lowest cost on test at the default review cost, though by a small margin that validation did not predict.

**Weaknesses.** The slowest to train, and more false alerts than the logistic regression at the chosen threshold (24 against 2 on test).

**Decision.** Rejected. More complex, with no measurable gain on validation.

### XGBoost

**Principle.** Builds small trees one after the other, each one correcting the errors of the previous ones. Regularisation limits overfitting.

**Why test it.** Boosted trees are often the best choice on tabular data.

**Settings.** `subsample=1.0`, `reg_lambda=10`, `min_child_weight=1`, `max_depth=3`, `learning_rate=0.2`, `colsample_bytree=0.5`. Cross-validated PR-AUC: 0.802.

**Results.** PR-AUC 0.776 on validation, 0.796 on test. Total cost on test: 2,924.

**Strengths.** Best cross-validated PR-AUC and good calibration. It has the lowest cost on test when a review is very cheap (section 8).

**Weaknesses.** Many settings to tune, and harder to explain and to validate than a linear model.

**Decision.** Rejected. Its gap with the logistic regression is not clear. It is the first model to test again with more data.

### LightGBM

**Principle.** Boosted trees too, grown leaf by leaf with features grouped into bins. This makes it fast on large volumes.

**Why test it.** It is the main alternative to XGBoost, and faster on large data.

**Settings.** `subsample=0.7`, `reg_lambda=1`, `num_leaves=7`, `min_child_samples=300`, `learning_rate=0.1`, `colsample_bytree=0.5`. Cross-validated PR-AUC: 0.798.

**Results.** PR-AUC 0.779 on validation, 0.788 on test. Total cost on test: 2,955.

**Strengths.** Best PR-AUC on validation, and good calibration.

**Weaknesses.** The gap with the logistic regression on validation is 0.008, with an interval from -0.017 to 0.032. This is not a clear difference.

**Decision.** Rejected. Ranked first on validation, but with no proof that it is better than a simpler model.

### Isolation Forest

**Principle.** Cuts the data at random and measures how quickly each transaction is isolated. Unusual transactions are isolated in fewer cuts.

**Why test it.** It does not need labels, which matters when frauds are not confirmed yet or are of a new type.

**Settings.** `n_estimators=100`, `max_samples=256`, `max_features=0.3`. Cross-validated PR-AUC: 0.303.

**Results.** PR-AUC 0.048 on validation, 0.087 on test. Total cost on test: 6,773.

**Strengths.** Far better than chance without having seen a label during training.

**Weaknesses.** Unusual does not mean fraudulent: at its threshold it raises 742 false alerts on test. Its PR-AUC also falls sharply between cross-validation and validation, so it is unstable. Its settings were chosen using labels, so the comparison is slightly generous to it.

**Decision.** Rejected as the main model. It could complete a supervised model to look for new types of fraud.

## 4. Imbalance strategies compared

Each strategy was tuned again with the same budget, on logistic regression and on the best tree-based model on validation.

- **None**: the data as it is.
- **Class weights**: errors on frauds weigh more during training, in proportion to their rarity.
- **Undersampling**: legitimate transactions are dropped at random until there is 1 fraud for 10 of them.
- **SMOTE**: synthetic frauds are created between real ones until the same 1 to 10 ratio.

<!-- table: strategies -->
| Model | Strategy | Validation PR-AUC | Validation cost | Test PR-AUC | Test cost |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | None | 0.771 | 4,691 | 0.809 | 2,959 |
| Logistic regression | class weights | 0.630 | 4,859 | 0.677 | 4,359 |
| Logistic regression | undersampling | 0.771 | 4,691 | 0.805 | 2,960 |
| Logistic regression | SMOTE | 0.704 | 4,774 | 0.747 | 4,326 |
| LightGBM | None | 0.779 | 4,688 | 0.788 | 2,955 |
| LightGBM | class weights | 0.769 | 4,700 | 0.788 | 2,934 |
| LightGBM | undersampling | 0.718 | 4,780 | 0.762 | 3,383 |
| LightGBM | SMOTE | 0.777 | 4,685 | 0.795 | 2,999 |
<!-- end -->

No strategy brings a clear gain on validation.

- **Logistic regression.** Class weights and SMOTE lower the PR-AUC, and both are clearly behind the best model on validation. Undersampling gives almost the same ranking as no treatment.
- **LightGBM.** Class weights and SMOTE change little. Undersampling is clearly worse: it throws away most of the legitimate transactions, and false alerts rise to 112 on validation.

Treatment also distorts probabilities, because the model learns from a fraud rate that does not exist in reality. The threshold already handles the imbalance here: it is moved to the point where the cost is lowest.

**Decision.** No treatment.

## 5. Benchmark table

Models are sorted by validation PR-AUC. The selected model is in bold. Thresholds come from validation in both tables. Isolation Forest and the amount rule do not output probabilities, so they have no Brier score.

### Validation: used to choose

<!-- table: validation -->
| Model | PR-AUC | 95% interval | ROC-AUC | Precision | Recall | F1 | F2 | MCC | Precision top 100 | Recall top 100 | Fraud amount found | Total cost | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.779 | 0.672 to 0.872 | 0.975 | 1.000 | 0.719 | 0.837 | 0.762 | 0.848 | 0.45 | 0.789 | 63.3% | 4,688 | 0.00031 |
| LightGBM + SMOTE | 0.777 | 0.667 to 0.874 | 0.964 | 0.975 | 0.684 | 0.804 | 0.728 | 0.817 | 0.45 | 0.789 | 63.3% | 4,685 | 0.00062 |
| XGBoost | 0.776 | 0.669 to 0.872 | 0.978 | 0.952 | 0.702 | 0.808 | 0.741 | 0.817 | 0.44 | 0.772 | 63.3% | 4,694 | 0.00032 |
| Logistic regression + undersampling | 0.771 | 0.664 to 0.870 | 0.973 | 0.953 | 0.719 | 0.820 | 0.756 | 0.828 | 0.45 | 0.789 | 63.4% | 4,691 | 0.00199 |
| **Logistic regression** | 0.771 | 0.663 to 0.870 | 0.968 | 0.953 | 0.719 | 0.820 | 0.756 | 0.828 | 0.45 | 0.789 | 63.4% | 4,691 | 0.00089 |
| LightGBM + class weights | 0.769 | 0.661 to 0.864 | 0.973 | 0.933 | 0.737 | 0.824 | 0.769 | 0.829 | 0.45 | 0.789 | 63.4% | 4,700 | 0.00075 |
| Random Forest | 0.762 | 0.649 to 0.865 | 0.959 | 0.616 | 0.789 | 0.692 | 0.748 | 0.697 | 0.45 | 0.789 | 63.4% | 4,838 | 0.00041 |
| LightGBM + undersampling | 0.718 | 0.595 to 0.831 | 0.978 | 0.291 | 0.807 | 0.428 | 0.596 | 0.484 | 0.45 | 0.789 | 67.4% | 4,780 | 0.00282 |
| Logistic regression + SMOTE | 0.704 | 0.586 to 0.811 | 0.968 | 0.733 | 0.772 | 0.752 | 0.764 | 0.752 | 0.46 | 0.807 | 63.4% | 4,774 | 0.00149 |
| Logistic regression + class weights | 0.630 | 0.500 to 0.751 | 0.975 | 0.571 | 0.772 | 0.657 | 0.721 | 0.664 | 0.45 | 0.789 | 63.4% | 4,859 | 0.02405 |
| Isolation Forest | 0.048 | 0.032 to 0.075 | 0.944 | 0.040 | 0.737 | 0.075 | 0.163 | 0.168 | 0.05 | 0.088 | 77.6% | 8,023 | n/a |
| Amount rule | 0.002 | 0.001 to 0.004 | 0.498 | 0.005 | 0.035 | 0.008 | 0.016 | 0.010 | 0.00 | 0.000 | 28.3% | 10,840 | n/a |
| Dummy | 0.001 | 0.001 to 0.001 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 0.000 | 0.0% | 12,231 | 0.00100 |
<!-- end -->

<!-- table: validation.counts -->
| Model | Frauds caught | Frauds missed | False alerts | Correctly ignored | Training (s) | Scoring (s) |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 41 | 16 | 0 | 56688 | 3.4 | 0.57 |
| LightGBM + SMOTE | 39 | 18 | 1 | 56687 | 3.7 | 0.57 |
| XGBoost | 40 | 17 | 2 | 56686 | 4.5 | 0.09 |
| Logistic regression + undersampling | 41 | 16 | 2 | 56686 | 0.1 | 0.01 |
| **Logistic regression** | 41 | 16 | 2 | 56686 | 0.3 | 0.05 |
| LightGBM + class weights | 42 | 15 | 3 | 56685 | 3.3 | 0.59 |
| Random Forest | 45 | 12 | 28 | 56660 | 25.2 | 0.15 |
| LightGBM + undersampling | 46 | 11 | 112 | 56576 | 0.2 | 0.67 |
| Logistic regression + SMOTE | 44 | 13 | 16 | 56672 | 0.4 | 0.01 |
| Logistic regression + class weights | 44 | 13 | 33 | 56655 | 0.3 | 0.01 |
| Isolation Forest | 42 | 15 | 1015 | 55673 | 0.5 | 0.25 |
| Amount rule | 2 | 55 | 412 | 56276 | 0.0 | 0.00 |
| Dummy | 0 | 57 | 0 | 56688 | 0.0 | 0.00 |
<!-- end -->

Gap between the best model on validation and the others (a positive gap favours the best model):

<!-- table: validation.gaps -->
| Compared with | PR-AUC gap | Low | High | Clear difference? |
| --- | --- | --- | --- | --- |
| Dummy | +0.778 | +0.671 | +0.871 | yes |
| Amount rule | +0.777 | +0.669 | +0.870 | yes |
| Logistic regression | +0.008 | -0.017 | +0.032 | no |
| Random Forest | +0.017 | -0.017 | +0.059 | no |
| XGBoost | +0.003 | -0.015 | +0.021 | no |
| Isolation Forest | +0.731 | +0.632 | +0.814 | yes |
| Logistic regression + class weights | +0.149 | +0.070 | +0.237 | yes |
| Logistic regression + undersampling | +0.007 | -0.017 | +0.032 | no |
| Logistic regression + SMOTE | +0.075 | +0.023 | +0.136 | yes |
| LightGBM + class weights | +0.010 | -0.012 | +0.038 | no |
| LightGBM + undersampling | +0.060 | +0.004 | +0.126 | yes |
| LightGBM + SMOTE | +0.002 | -0.016 | +0.023 | no |
<!-- end -->

### Test: used once, to measure

<!-- table: test -->
| Model | PR-AUC | 95% interval | ROC-AUC | Precision | Recall | F1 | F2 | MCC | Precision top 100 | Recall top 100 | Fraud amount found | Total cost | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.788 | 0.691 to 0.870 | 0.970 | 0.963 | 0.703 | 0.812 | 0.743 | 0.822 | 0.58 | 0.784 | 65.3% | 2,955 | 0.00040 |
| LightGBM + SMOTE | 0.795 | 0.705 to 0.876 | 0.963 | 0.945 | 0.703 | 0.806 | 0.741 | 0.815 | 0.58 | 0.784 | 64.8% | 2,999 | 0.00066 |
| XGBoost | 0.796 | 0.703 to 0.875 | 0.976 | 0.964 | 0.716 | 0.822 | 0.755 | 0.831 | 0.58 | 0.784 | 65.7% | 2,924 | 0.00039 |
| Logistic regression + undersampling | 0.805 | 0.714 to 0.883 | 0.980 | 0.946 | 0.716 | 0.815 | 0.753 | 0.823 | 0.58 | 0.784 | 65.3% | 2,960 | 0.00208 |
| **Logistic regression** | 0.809 | 0.719 to 0.886 | 0.977 | 0.963 | 0.703 | 0.812 | 0.743 | 0.822 | 0.58 | 0.784 | 65.2% | 2,959 | 0.00103 |
| LightGBM + class weights | 0.788 | 0.691 to 0.869 | 0.974 | 0.932 | 0.743 | 0.827 | 0.775 | 0.832 | 0.58 | 0.784 | 65.8% | 2,934 | 0.00074 |
| Random Forest | 0.777 | 0.681 to 0.861 | 0.947 | 0.704 | 0.770 | 0.735 | 0.756 | 0.736 | 0.58 | 0.784 | 68.4% | 2,844 | 0.00049 |
| LightGBM + undersampling | 0.762 | 0.663 to 0.846 | 0.985 | 0.391 | 0.797 | 0.524 | 0.660 | 0.557 | 0.57 | 0.770 | 66.0% | 3,383 | 0.00242 |
| Logistic regression + SMOTE | 0.747 | 0.646 to 0.835 | 0.984 | 0.785 | 0.689 | 0.734 | 0.706 | 0.735 | 0.57 | 0.770 | 48.2% | 4,326 | 0.00140 |
| Logistic regression + class weights | 0.677 | 0.565 to 0.794 | 0.985 | 0.722 | 0.703 | 0.712 | 0.707 | 0.712 | 0.55 | 0.743 | 48.3% | 4,359 | 0.02134 |
| Isolation Forest | 0.087 | 0.060 to 0.125 | 0.957 | 0.067 | 0.716 | 0.122 | 0.243 | 0.216 | 0.12 | 0.162 | 63.8% | 6,773 | n/a |
| Amount rule | 0.001 | 0.001 to 0.003 | 0.385 | 0.004 | 0.014 | 0.006 | 0.009 | 0.004 | 0.00 | 0.000 | 19.5% | 7,603 | n/a |
| Dummy | 0.001 | 0.001 to 0.002 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 0.000 | 0.0% | 7,728 | 0.00130 |
<!-- end -->

<!-- table: test.counts -->
| Model | Frauds caught | Frauds missed | False alerts | Correctly ignored | Training (s) | Scoring (s) |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 52 | 22 | 2 | 56670 | 3.4 | 0.57 |
| LightGBM + SMOTE | 52 | 22 | 3 | 56669 | 3.7 | 0.58 |
| XGBoost | 53 | 21 | 2 | 56670 | 4.5 | 0.09 |
| Logistic regression + undersampling | 53 | 21 | 3 | 56669 | 0.1 | 0.02 |
| **Logistic regression** | 52 | 22 | 2 | 56670 | 0.3 | 0.02 |
| LightGBM + class weights | 55 | 19 | 4 | 56668 | 3.3 | 0.59 |
| Random Forest | 57 | 17 | 24 | 56648 | 25.2 | 0.15 |
| LightGBM + undersampling | 59 | 15 | 92 | 56580 | 0.2 | 0.63 |
| Logistic regression + SMOTE | 51 | 23 | 14 | 56658 | 0.4 | 0.01 |
| Logistic regression + class weights | 52 | 22 | 20 | 56652 | 0.3 | 0.01 |
| Isolation Forest | 53 | 21 | 742 | 55930 | 0.5 | 0.23 |
| Amount rule | 1 | 73 | 275 | 56397 | 0.0 | 0.00 |
| Dummy | 0 | 74 | 0 | 56672 | 0.0 | 0.00 |
<!-- end -->

Gap between the selected model and the others on test (a positive gap favours the selected model):

<!-- table: test.gaps -->
| Compared with | PR-AUC gap | Low | High | Clear difference? |
| --- | --- | --- | --- | --- |
| Dummy | +0.808 | +0.717 | +0.885 | yes |
| Amount rule | +0.808 | +0.717 | +0.884 | yes |
| Random Forest | +0.032 | +0.006 | +0.063 | yes |
| XGBoost | +0.013 | -0.011 | +0.039 | no |
| LightGBM | +0.021 | -0.005 | +0.050 | no |
| Isolation Forest | +0.722 | +0.646 | +0.787 | yes |
| Logistic regression + class weights | +0.132 | +0.050 | +0.215 | yes |
| Logistic regression + undersampling | +0.004 | -0.002 | +0.013 | no |
| Logistic regression + SMOTE | +0.062 | +0.021 | +0.114 | yes |
| LightGBM + class weights | +0.021 | -0.005 | +0.050 | no |
| LightGBM + undersampling | +0.047 | +0.015 | +0.088 | yes |
| LightGBM + SMOTE | +0.014 | -0.005 | +0.035 | no |
<!-- end -->

All models are trained and scored on a single core. Times depend on the computer and change slightly from one run to the next.

![Precision-recall curves](../reports/figures/pr_curves.png)

![PR-AUC with intervals](../reports/figures/pr_auc_intervals.png)

**Reading the results.** The best models are very close. With so few frauds, the intervals overlap widely and the ranking between them is not reliable: LightGBM is first on validation, logistic regression is first on test. Neither ranking proves that one is better than the other. The clear gaps are with the baselines and Isolation Forest.

**Calibration.**

![Calibration](../reports/figures/calibration.png)

XGBoost and LightGBM have the best Brier scores. The logistic regression is badly calibrated: transactions with a modest predicted probability are nearly all frauds. Its Brier score on test (0.00103) is only slightly better than the one of the dummy model (0.00130). This does not change the ranking or the alerts, but its score must not be presented as a probability of fraud. If the bank needs one, a calibration step has to be added and validated on new data.

## 6. Error analysis

Test set, at the threshold chosen on validation. The rank is the position of the transaction when all of them are sorted from most to least suspicious.

<!-- table: errors -->
| Outcome | Transactions | Total amount | Median amount | Largest amount | Median rank |
| --- | --- | --- | --- | --- | --- |
| caught fraud | 52 | 5,038.45 | 1.79 | 1,504.93 | 26 |
| missed fraud | 22 | 2,689.22 | 8.64 | 1,096.99 | 264 |
| false alert | 2 | 2.99 | 1.50 | 1.99 | 53 |
<!-- end -->

**Missed frauds.** 22 frauds out of 74 are missed, for a total of 2,689. The largest one, 1,097, makes up a large part of that amount: the total cost depends heavily on a few transactions. Half of the missed frauds are ranked beyond position 264, so lowering the threshold a little would not bring them back. To the model, they look like ordinary payments (section 7).

**False alerts.** There are only 2, for very small amounts. The threshold is therefore strict: the model alerts when it is almost certain.

**All models hit the same wall.** Beyond roughly three quarters of the frauds found, the precision of every model collapses (see the curves above). This suggests that the remaining frauds are hard to see with these features, whatever the algorithm.

## 7. Explainability

SHAP splits each score into one contribution per feature. A positive value pushes the transaction towards fraud. Values are in log-odds, the scale on which the logistic regression adds its terms. They are computed on all test frauds and a random sample of 2,000 legitimate transactions.

![SHAP summary](../reports/figures/shap_summary.png)

<!-- table: shap -->
| Feature | Mean absolute SHAP | Mean SHAP, caught frauds | Mean SHAP, missed frauds |
| --- | --- | --- | --- |
| V14 | 0.196 | +1.913 | +0.538 |
| V3 | 0.085 | +0.326 | +0.136 |
| V4 | 0.082 | +0.306 | +0.135 |
| V10 | 0.080 | +0.399 | +0.068 |
| V11 | 0.080 | +0.246 | +0.020 |
| V17 | 0.079 | +0.457 | -0.088 |
| V12 | 0.077 | +0.613 | +0.055 |
| V16 | 0.065 | +0.256 | -0.036 |
<!-- end -->

- `V14` weighs the most: low values push strongly towards fraud. `V3`, `V10`, `V12`, `V16` and `V17` act in the same direction, `V4` and `V11` in the opposite one.
- The missed frauds show these signals much more weakly. `V14` still points towards fraud on average, but far less, and the other contributions are small or slightly negative. The total stays below the threshold.
- The amount adds very little.

`V1` to `V28` are anonymised. These results say which components the model uses, not what they mean, and no business meaning should be given to them. SHAP also describes the model, not the causes of fraud.

## 8. Conclusion

**Selected model: Logistic regression, without imbalance treatment, alert threshold 0.0139.**

LightGBM is slightly ahead on validation, but the gap is not clear and the cost is practically the same (4,688 against 4,691). The rule written before the results therefore keeps the simplest model. It is also the easiest to explain, to validate independently and to monitor.

**Results on test**

- PR-AUC 0.809, 95% interval from 0.719 to 0.886.
- 54 alerts, of which 52 are frauds: precision 96.3%, recall 70.3%.
- 65.2% of the fraudulent amount is detected.

**Gain over the references.** Total cost on test is 2,959, against 7,728 without any alert (62% lower) and 7,603 with the amount rule (61% lower).

**Fraud avoided against review work.** At the chosen threshold, reviewers open 54 files for 56,746 transactions. If they can handle the 100 most suspicious ones instead, they find 58 frauds rather than 52. The bank can choose between the two depending on its review capacity.

![Cost by threshold](../reports/figures/cost_by_threshold.png)

The cost curve is flat just below the chosen threshold and rises just above it, because large frauds start to be missed. The threshold therefore sits at the edge of the safe zone. The lowest cost on validation put it there, and it was not moved after seeing the test. In practice, a slightly lower threshold would be more prudent, for a few more alerts.

**Sensitivity to the review cost.** For each assumption, the threshold is chosen again on validation and applied to test. The table gives the total cost on test.

<!-- table: sensitivity -->
| Model | Review cost 1 | Review cost 2 | Review cost 5 | Review cost 10 | Review cost 20 | Review cost 50 |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 3,035 | 2,793 | 2,955 | 3,225 | 3,765 | 5,385 |
| LightGBM + SMOTE | 2,293 | 2,798 | 2,999 | 3,274 | 3,824 | 6,370 |
| XGBoost | 2,202 | 2,668 | 2,924 | 3,237 | 3,767 | 5,986 |
| Logistic regression + undersampling | 3,272 | 2,792 | 2,960 | 3,240 | 3,800 | 5,480 |
| Logistic regression | 3,376 | 2,797 | 2,959 | 3,229 | 3,769 | 5,389 |
| LightGBM + class weights | 2,807 | 2,987 | 2,934 | 4,254 | 4,784 | 6,374 |
| Random Forest | 3,188 | 3,392 | 2,844 | 3,249 | 4,180 | 5,880 |
| LightGBM + undersampling | 2,956 | 2,930 | 3,383 | 3,408 | 4,048 | 5,465 |
| Logistic regression + SMOTE | 2,741 | 3,132 | 4,326 | 4,651 | 5,301 | 7,161 |
| Logistic regression + class weights | 2,766 | 3,160 | 4,359 | 4,741 | 5,397 | 7,407 |
| Isolation Forest | 3,593 | 4,388 | 6,773 | 8,424 | 7,728 | 7,728 |
| Amount rule | 4,734 | 6,175 | 7,603 | 8,708 | 7,728 | 7,728 |
| Dummy | 7,728 | 7,728 | 7,728 | 7,728 | 7,728 | 7,728 |
<!-- end -->

![Cost sensitivity](../reports/figures/cost_sensitivity.png)

From a review cost of 5 to 20, the logistic regression, XGBoost and LightGBM cost about the same. If a review is almost free, the choice is less obvious: at 1 per alert, XGBoost costs 2,202 against 3,376 for the logistic regression. A bank with very cheap reviews should compare them again on its own data.

**Is it useful for a bank?** Yes as a method and as a first filter that ranks transactions for reviewers. Not as it stands: it misses about three frauds in ten and was trained on old data. Section 9 lists what is needed first.

## 9. Limits and controls before production

**Limits**

- **Old and short data.** Two days in September 2013. Fraud patterns, cards and authentication rules have changed since.
- **Few frauds.** 57 in validation and 74 in test. The intervals are wide and small gaps between models mean little.
- **A rule that favours simplicity.** With few frauds, intervals are wide, so a complex model needs a large advantage to be selected. More data could show a real advantage for boosted trees.
- **Anonymised features.** `V1` to `V28` cannot be interpreted, so an alert cannot be explained in business terms to a customer, an analyst or a supervisor.
- **PCA fitted by the publisher.** We do not know which data it was fitted on. If it used both days, a little information about the test period is in the features, and we cannot check it.
- **Near duplicates and repeated fraud.** Without a card id, several frauds on the same card may fall on both sides of a split.
- **Simplified cost.** The cost assumes that every reviewed fraud is fully recovered and ignores the inconvenience of a blocked payment for a genuine customer.
- **Perfect labels.** Labels are taken as known at once. In a bank, they arrive after days or weeks.

**Controls before any production use**

1. Test again on recent data from the bank, over several months, with its own features.
2. Independent validation by a team that did not build the model, including data quality, code and documentation.
3. Human review of alerts. The model ranks transactions, a person decides.
4. Monitoring of feature drift, score distribution, alert volume, precision of reviewed alerts and confirmed frauds that were missed, with thresholds that trigger a review of the model.
5. A random sample of transactions without alert sent to review, to estimate the frauds the model does not see.
6. Fairness and data protection checks, which this anonymised dataset does not allow.
7. Version control of the data, settings, model and threshold, with a tested way back to the previous version.
