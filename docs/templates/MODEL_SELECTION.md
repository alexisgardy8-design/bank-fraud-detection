# Model selection

How the fraud detection model was chosen, and what it can and cannot do. Every number below is read from the files in `reports/`, which `python main.py` generates.

## 1. Problem and data

A bank wants to flag fraudulent card payments so that a team can review them. Missing a fraud costs its amount. Raising an alert costs review time. The model has to rank transactions so that the review time goes to the right ones.

The data is the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (Machine Learning Group, ULB): two days of European card payments in September 2013. It contains `Time`, `Amount`, the label `Class` and 28 anonymised PCA components, `V1` to `V28`.

**Checks at import.** The file has {{duplicates.rows_before:,}} rows, {{duplicates.frauds_before}} frauds and no missing value. {{duplicates.rows_removed:,}} exact duplicates were removed, including {{duplicates.frauds_removed}} frauds, which leaves {{duplicates.rows_after:,}} rows and {{duplicates.frauds_after}} frauds. Keeping them would count the same observation several times and could place copies on both sides of a split. Some may be genuine repeated payments: the file has no transaction id to tell.

**Features.** The models receive `V1` to `V28` and `log(1 + Amount)`, because amounts are very skewed. `Time` is only used to split the data: two days are not enough to learn a daily pattern.

## 2. Evaluation protocol, and why PR-AUC

**Split by time.** The model is trained on the past and judged on what comes next, as it would be in a bank.

{{table.splits}}

**Rules followed**

1. Hyperparameters are tuned inside the training period, with {{settings.tuning.n_folds}} expanding-window folds and {{settings.tuning.n_candidates}} random configurations for every model. Each fold trains on the past and is scored on the period just after.
2. Scaling and resampling are part of the pipeline, so they are fitted again on the training side of each fold. Validation and test data are never resampled.
3. The model and its threshold are chosen on validation only.
4. The test set is scored once, after the choice is written to `reports/selection.json`. All models are scored in that single pass, for comparison only.
5. The final model is not retrained on validation data, so that the threshold still matches the model it was chosen for.

**Selection rule, written before the results.** Start from the best PR-AUC on validation. Compare it with every other model using a paired bootstrap ({{settings.bootstrap.n_draws:,}} draws). If the 95% interval of the gap contains zero, the two models cannot be told apart. Among the models that cannot be told apart from the best, keep the simplest.

**Why PR-AUC.** Frauds are {{split.test.fraud_rate:.2%}} of the test set. PR-AUC (average precision) looks at the quality of the alerts: of the transactions flagged, how many are frauds, and how many frauds are found. A random score gets a PR-AUC equal to the fraud rate. ROC-AUC is reported too, but it is flattering here, because its false positive rate is divided by a huge number of legitimate transactions.

**Why not accuracy.** The dummy model never raises an alert and finds no fraud. Its test accuracy is {{test.dummy.accuracy:.2%}}.

**Business cost.** Total cost = amount of missed frauds + {{settings.business.review_cost}} per alert reviewed. The review cost is an assumption, set in `config/settings.yaml` and varied in section 8. The threshold is the one with the lowest cost on validation. Costs are in the currency of the `Amount` column.

## 3. Approaches tested

All models in this section are trained without imbalance treatment, so that they are compared on equal terms.

### Dummy

**Principle.** Gives every transaction the same score, the fraud rate of the training period. It never raises an alert.

**Why test it.** It shows the cost of doing nothing and how misleading accuracy is.

**Settings.** None to tune.

**Results.** PR-AUC {{validation.dummy.pr_auc:.3f}} on validation, {{test.dummy.pr_auc:.3f}} on test. Total cost on test: {{test.dummy.total_cost:,.0f}}.

**Strengths.** None, it is a floor.

**Weaknesses.** Finds no fraud.

**Decision.** Rejected. Reference only.

### Amount rule

**Principle.** Ranks transactions by amount, the largest first. Everything above a threshold is an alert.

**Why test it.** A simple rule is what a bank could apply without any model.

**Settings.** None to tune.

**Results.** PR-AUC {{validation.amount_rule.pr_auc:.3f}} on validation, {{test.amount_rule.pr_auc:.3f}} on test. Total cost on test: {{test.amount_rule.total_cost:,.0f}}.

**Strengths.** Immediate to understand and to apply.

**Weaknesses.** Many frauds are for very small amounts, so the rule looks in the wrong place. On test it raises {{test.amount_rule.fp}} false alerts for {{test.amount_rule.tp}} fraud caught.

**Decision.** Rejected. Reference only.

### Logistic regression

**Principle.** Adds up the features with one weight each and turns the total into a score between 0 and 1. A penalty keeps the weights small.

**Why test it.** It is the usual standard in banking risk: fast, stable and easy to audit.

**Settings.** {{params.logistic_regression}}. Cross-validated PR-AUC: {{cv.logistic_regression:.3f}}.

**Results.** PR-AUC {{validation.logistic_regression.pr_auc:.3f}} on validation, {{test.logistic_regression.pr_auc:.3f}} on test. Total cost on test: {{test.logistic_regression.total_cost:,.0f}}.

**Strengths.** Cannot be told apart from the best model on validation. It trains in {{validation.logistic_regression.train_seconds:.1f}} s and one weight per feature describes it completely.

**Weaknesses.** It only sees additive effects. Its probabilities are far too low (see the calibration part of section 5), because the search chose a strong penalty. The score is good for ranking, not for reading as a probability.

**Decision.** **Selected.** It is the simplest model among those that cannot be told apart from the best.

### Random Forest

**Principle.** Trains many decision trees on random parts of the data and averages their votes. Averaging makes the result more stable than a single tree.

**Why test it.** It captures interactions between features with little preparation.

**Settings.** {{params.random_forest}}. Cross-validated PR-AUC: {{cv.random_forest:.3f}}.

**Results.** PR-AUC {{validation.random_forest.pr_auc:.3f}} on validation, {{test.random_forest.pr_auc:.3f}} on test. Total cost on test: {{test.random_forest.total_cost:,.0f}}.

**Strengths.** Lowest cost on test at the default review cost, though by a small margin that validation did not predict.

**Weaknesses.** The slowest to train ({{validation.random_forest.train_seconds:.0f}} s), and more false alerts than the logistic regression at the chosen threshold ({{test.random_forest.fp}} against {{test.logistic_regression.fp}} on test).

**Decision.** Rejected. More complex, with no measurable gain on validation.

### XGBoost

**Principle.** Builds small trees one after the other, each one correcting the errors of the previous ones. Regularisation limits overfitting.

**Why test it.** Boosted trees are often the best choice on tabular data.

**Settings.** {{params.xgboost}}. Cross-validated PR-AUC: {{cv.xgboost:.3f}}.

**Results.** PR-AUC {{validation.xgboost.pr_auc:.3f}} on validation, {{test.xgboost.pr_auc:.3f}} on test. Total cost on test: {{test.xgboost.total_cost:,.0f}}.

**Strengths.** Best cross-validated PR-AUC and good calibration. It has the lowest cost on test when a review is very cheap (section 8).

**Weaknesses.** Many settings to tune, and harder to explain and to validate than a linear model.

**Decision.** Rejected. Its gap with the logistic regression is not clear. It is the first model to test again with more data.

### LightGBM

**Principle.** Boosted trees too, grown leaf by leaf with features grouped into bins. This makes it fast on large volumes.

**Why test it.** It is the main alternative to XGBoost, and faster on large data.

**Settings.** {{params.lightgbm}}. Cross-validated PR-AUC: {{cv.lightgbm:.3f}}.

**Results.** PR-AUC {{validation.lightgbm.pr_auc:.3f}} on validation, {{test.lightgbm.pr_auc:.3f}} on test. Total cost on test: {{test.lightgbm.total_cost:,.0f}}.

**Strengths.** Best PR-AUC on validation, and good calibration.

**Weaknesses.** The gap with the logistic regression on validation is {{gap.validation.logistic_regression.gap:.3f}}, with an interval from {{gap.validation.logistic_regression.gap_low:.3f}} to {{gap.validation.logistic_regression.gap_high:.3f}}. This is not a clear difference.

**Decision.** Rejected. Ranked first on validation, but with no proof that it is better than a simpler model.

### Isolation Forest

**Principle.** Cuts the data at random and measures how quickly each transaction is isolated. Unusual transactions are isolated in fewer cuts.

**Why test it.** It does not need labels, which matters when frauds are not confirmed yet or are of a new type.

**Settings.** {{params.isolation_forest}}. Cross-validated PR-AUC: {{cv.isolation_forest:.3f}}.

**Results.** PR-AUC {{validation.isolation_forest.pr_auc:.3f}} on validation, {{test.isolation_forest.pr_auc:.3f}} on test. Total cost on test: {{test.isolation_forest.total_cost:,.0f}}.

**Strengths.** Far better than chance without having seen a label during training.

**Weaknesses.** Unusual does not mean fraudulent: at its threshold it raises {{test.isolation_forest.fp}} false alerts on test. Its PR-AUC also falls sharply between cross-validation and validation, so it is unstable. Its settings were chosen using labels, so the comparison is slightly generous to it.

**Decision.** Rejected as the main model. It could complete a supervised model to look for new types of fraud.

## 4. Imbalance strategies compared

Each strategy was tuned again with the same budget, on logistic regression and on the best tree-based model on validation.

- **None**: the data as it is.
- **Class weights**: errors on frauds weigh more during training, in proportion to their rarity.
- **Undersampling**: legitimate transactions are dropped at random until there is 1 fraud for 10 of them.
- **SMOTE**: synthetic frauds are created between real ones until the same 1 to 10 ratio.

| Model | Strategy | Validation PR-AUC | Validation cost | Test PR-AUC | Test cost |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | None | {{validation.logistic_regression.pr_auc:.3f}} | {{validation.logistic_regression.total_cost:,.0f}} | {{test.logistic_regression.pr_auc:.3f}} | {{test.logistic_regression.total_cost:,.0f}} |
| Logistic regression | Class weights | {{validation.logistic_regression + class_weight.pr_auc:.3f}} | {{validation.logistic_regression + class_weight.total_cost:,.0f}} | {{test.logistic_regression + class_weight.pr_auc:.3f}} | {{test.logistic_regression + class_weight.total_cost:,.0f}} |
| Logistic regression | Undersampling | {{validation.logistic_regression + undersampling.pr_auc:.3f}} | {{validation.logistic_regression + undersampling.total_cost:,.0f}} | {{test.logistic_regression + undersampling.pr_auc:.3f}} | {{test.logistic_regression + undersampling.total_cost:,.0f}} |
| Logistic regression | SMOTE | {{validation.logistic_regression + smote.pr_auc:.3f}} | {{validation.logistic_regression + smote.total_cost:,.0f}} | {{test.logistic_regression + smote.pr_auc:.3f}} | {{test.logistic_regression + smote.total_cost:,.0f}} |
| LightGBM | None | {{validation.lightgbm.pr_auc:.3f}} | {{validation.lightgbm.total_cost:,.0f}} | {{test.lightgbm.pr_auc:.3f}} | {{test.lightgbm.total_cost:,.0f}} |
| LightGBM | Class weights | {{validation.lightgbm + class_weight.pr_auc:.3f}} | {{validation.lightgbm + class_weight.total_cost:,.0f}} | {{test.lightgbm + class_weight.pr_auc:.3f}} | {{test.lightgbm + class_weight.total_cost:,.0f}} |
| LightGBM | Undersampling | {{validation.lightgbm + undersampling.pr_auc:.3f}} | {{validation.lightgbm + undersampling.total_cost:,.0f}} | {{test.lightgbm + undersampling.pr_auc:.3f}} | {{test.lightgbm + undersampling.total_cost:,.0f}} |
| LightGBM | SMOTE | {{validation.lightgbm + smote.pr_auc:.3f}} | {{validation.lightgbm + smote.total_cost:,.0f}} | {{test.lightgbm + smote.pr_auc:.3f}} | {{test.lightgbm + smote.total_cost:,.0f}} |

No strategy brings a clear gain on validation.

- **Logistic regression.** Class weights and SMOTE lower the PR-AUC, and both are clearly behind the best model on validation. Undersampling gives almost the same ranking as no treatment.
- **LightGBM.** Class weights and SMOTE change little. Undersampling is clearly worse: it throws away most of the legitimate transactions, and false alerts rise to {{validation.lightgbm + undersampling.fp}} on validation.

Treatment also distorts probabilities, because the model learns from a fraud rate that does not exist in reality. The threshold already handles the imbalance here: it is moved to the point where the cost is lowest.

**Decision.** No treatment.

## 5. Benchmark table

Models are sorted by validation PR-AUC. The selected model is in bold. Thresholds come from validation in both tables. Isolation Forest and the amount rule do not output probabilities, so they have no Brier score.

### Validation: used to choose

{{table.validation}}

{{table.validation.counts}}

Gap between the best model on validation and the others (a positive gap favours the best model):

{{table.validation.gaps}}

### Test: used once, to measure

{{table.test}}

{{table.test.counts}}

Gap between the selected model and the others on test (a positive gap favours the selected model):

{{table.test.gaps}}

All models are trained and scored on a single core. Times depend on the computer and change slightly from one run to the next.

![Precision-recall curves](../reports/figures/pr_curves.png)

![PR-AUC with intervals](../reports/figures/pr_auc_intervals.png)

**Reading the results.** The best models are very close. With so few frauds, the intervals overlap widely and the ranking between them is not reliable: LightGBM is first on validation, logistic regression is first on test. Neither ranking proves that one is better than the other. The clear gaps are with the baselines and Isolation Forest.

**Calibration.**

![Calibration](../reports/figures/calibration.png)

XGBoost and LightGBM have the best Brier scores. The logistic regression is badly calibrated: transactions with a modest predicted probability are nearly all frauds. Its Brier score on test ({{test.selected.brier:.5f}}) is only slightly better than the one of the dummy model ({{test.dummy.brier:.5f}}). This does not change the ranking or the alerts, but its score must not be presented as a probability of fraud. If the bank needs one, a calibration step has to be added and validated on new data.

## 6. Error analysis

Test set, at the threshold chosen on validation. The rank is the position of the transaction when all of them are sorted from most to least suspicious.

{{table.errors}}

**Missed frauds.** {{errors.missed fraud.transactions}} frauds out of {{split.test.frauds}} are missed, for a total of {{errors.missed fraud.total_amount:,.0f}}. The largest one, {{errors.missed fraud.max_amount:,.0f}}, makes up a large part of that amount: the total cost depends heavily on a few transactions. Half of the missed frauds are ranked beyond position {{errors.missed fraud.median_rank:,.0f}}, so lowering the threshold a little would not bring them back. To the model, they look like ordinary payments (section 7).

**False alerts.** There are only {{errors.false alert.transactions}}, for very small amounts. The threshold is therefore strict: the model alerts when it is almost certain.

**All models hit the same wall.** Beyond roughly three quarters of the frauds found, the precision of every model collapses (see the curves above). This suggests that the remaining frauds are hard to see with these features, whatever the algorithm.

## 7. Explainability

SHAP splits each score into one contribution per feature. A positive value pushes the transaction towards fraud. Values are in log-odds, the scale on which the logistic regression adds its terms. They are computed on all test frauds and a random sample of {{settings.shap.legitimate_rows:,}} legitimate transactions.

![SHAP summary](../reports/figures/shap_summary.png)

{{table.shap}}

- `V14` weighs the most: low values push strongly towards fraud. `V3`, `V10`, `V12`, `V16` and `V17` act in the same direction, `V4` and `V11` in the opposite one.
- The missed frauds show these signals much more weakly. `V14` still points towards fraud on average, but far less, and the other contributions are small or slightly negative. The total stays below the threshold.
- The amount adds very little.

`V1` to `V28` are anonymised. These results say which components the model uses, not what they mean, and no business meaning should be given to them. SHAP also describes the model, not the causes of fraud.

## 8. Conclusion

**Selected model: {{selected}}, without imbalance treatment, alert threshold {{threshold:.4f}}.**

LightGBM is slightly ahead on validation, but the gap is not clear and the cost is practically the same ({{validation.leader.total_cost:,.0f}} against {{validation.selected.total_cost:,.0f}}). The rule written before the results therefore keeps the simplest model. It is also the easiest to explain, to validate independently and to monitor.

**Results on test**

- PR-AUC {{test.selected.pr_auc:.3f}}, 95% interval from {{test.selected.pr_auc_low:.3f}} to {{test.selected.pr_auc_high:.3f}}.
- {{test.selected.alerts}} alerts, of which {{test.selected.tp}} are frauds: precision {{test.selected.precision:.1%}}, recall {{test.selected.recall:.1%}}.
- {{test.selected.fraud_amount_detected:.1%}} of the fraudulent amount is detected.

**Gain over the references.** Total cost on test is {{test.selected.total_cost:,.0f}}, against {{test.dummy.total_cost:,.0f}} without any alert ({{test.saving_vs_dummy:.0%}} lower) and {{test.amount_rule.total_cost:,.0f}} with the amount rule ({{test.saving_vs_amount_rule:.0%}} lower).

**Fraud avoided against review work.** At the chosen threshold, reviewers open {{test.selected.alerts}} files for {{split.test.rows:,}} transactions. If they can handle the {{settings.business.top_k}} most suspicious ones instead, they find {{test.selected.frauds_in_top_k}} frauds rather than {{test.selected.tp}}. The bank can choose between the two depending on its review capacity.

![Cost by threshold](../reports/figures/cost_by_threshold.png)

The cost curve is flat just below the chosen threshold and rises just above it, because large frauds start to be missed. The threshold therefore sits at the edge of the safe zone. The lowest cost on validation put it there, and it was not moved after seeing the test. In practice, a slightly lower threshold would be more prudent, for a few more alerts.

**Sensitivity to the review cost.** For each assumption, the threshold is chosen again on validation and applied to test. The table gives the total cost on test.

{{table.sensitivity}}

![Cost sensitivity](../reports/figures/cost_sensitivity.png)

From a review cost of 5 to 20, the logistic regression, XGBoost and LightGBM cost about the same. If a review is almost free, the choice is less obvious: at 1 per alert, XGBoost costs {{sensitivity.1.xgboost.test_cost:,.0f}} against {{sensitivity.1.logistic_regression.test_cost:,.0f}} for the logistic regression. A bank with very cheap reviews should compare them again on its own data.

**Is it useful for a bank?** Yes as a method and as a first filter that ranks transactions for reviewers. Not as it stands: it misses about three frauds in ten and was trained on old data. Section 9 lists what is needed first.

## 9. Limits and controls before production

**Limits**

- **Old and short data.** Two days in September 2013. Fraud patterns, cards and authentication rules have changed since.
- **Few frauds.** {{split.validation.frauds}} in validation and {{split.test.frauds}} in test. The intervals are wide and small gaps between models mean little.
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
