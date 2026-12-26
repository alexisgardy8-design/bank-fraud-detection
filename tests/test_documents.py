"""The numbers in the documents must be those of the generated reports."""

import json

import pandas as pd
import pytest

from src.data import ROOT
from src.report import DOCUMENTS, make_tables, pretty, refresh_tables

README, MODEL_SELECTION = DOCUMENTS
REPORTS = ROOT / "reports"


def table_rows(text, first_header, required_header):
    """Yield (section, model, {header: value}) for the benchmark tables of a document."""
    section, headers = "", None
    for line in text.splitlines():
        if line.startswith("#"):
            section = line.lower()
        if not line.startswith("|"):
            headers = None
            continue
        cells = [cell.strip().replace("*", "") for cell in line.strip("|").split("|")]
        if headers is None:
            headers = cells
        elif headers[0] == first_header and required_header in headers and cells[0] != "---":
            yield section, cells[0], dict(zip(headers, cells))


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_tables_are_up_to_date(path):
    text = path.read_text(encoding="utf-8")
    assert text == refresh_tables(text, make_tables())


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_benchmark_tables_match_metrics_csv(path):
    # Independent of the code that writes the tables: read them back from the Markdown.
    metrics = pd.read_csv(REPORTS / "metrics.csv")
    metrics["label"] = metrics["candidate"].map(pretty)
    metrics = metrics.set_index(["split", "label"])
    checked = 0
    for section, model, row in table_rows(path.read_text(encoding="utf-8"), "Model", "PR-AUC"):
        split = "validation" if "validation" in section else "test"
        assert split in section, "each benchmark table must sit under a validation or test heading"
        expected = metrics.loc[(split, model)]
        for header, column in {"PR-AUC": "pr_auc", "Precision": "precision", "Recall": "recall"}.items():
            assert float(row[header]) == pytest.approx(expected[column], abs=0.0005)
        assert float(row["Total cost"].replace(",", "")) == pytest.approx(expected["total_cost"], abs=0.5)
        checked += 1
    assert checked >= 7


def expected_sentences():
    """Rebuild, from the reports, the parts of sentences that quote a result."""
    selection = json.loads((REPORTS / "selection.json").read_text(encoding="utf-8"))
    duplicates = json.loads((REPORTS / "duplicates.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(REPORTS / "metrics.csv").set_index(["split", "candidate"])
    search = pd.read_csv(REPORTS / "hyperparameters.csv").set_index("candidate")
    gaps = pd.read_csv(REPORTS / "comparisons.csv").set_index(["split", "other"])
    errors = pd.read_csv(REPORTS / "error_analysis.csv").set_index("outcome")
    sensitivity = pd.read_csv(REPORTS / "cost_sensitivity.csv").set_index(["review_cost", "candidate"])["test_cost"]
    splits = pd.read_csv(REPORTS / "splits.csv").set_index("split")

    val, test = metrics.loc["validation"], metrics.loc["test"]
    name, leader = selection["selected"], selection["leader"]
    best, rows, frauds = test.loc[name], splits.loc["test", "rows"], splits.loc["test", "frauds"]
    alerts = best["tp"] + best["fp"]
    saving = 1 - best["total_cost"] / test["total_cost"]
    gap, missed = gaps.loc[("validation", name)], errors.loc["missed fraud"]

    readme = [
        f"**{pretty(name)} is selected.**",
        f"raises {alerts} alerts, {best['tp']} of them real frauds, out of {frauds} frauds in {rows:,} transactions",
        f"detects {best['fraud_amount_detected']:.0%} of the fraudulent amount",
        f"lowers the total cost by {saving['dummy']:.0%}",
        f"{pretty(leader)} was slightly ahead on validation",
        f"with {frauds} frauds in the test set",
    ]
    report = [
        f"{duplicates['rows_before']:,} rows, {duplicates['frauds_before']} frauds",
        f"{duplicates['rows_removed']:,} exact duplicates were removed, including {duplicates['frauds_removed']} frauds",
        f"leaves {duplicates['rows_after']:,} rows and {duplicates['frauds_after']} frauds",
        f"Frauds are {splits.loc['test', 'fraud_rate']:.2%} of the test set",
        f"Its test accuracy is {test.loc['dummy', 'accuracy']:.2%}",
        f"{test.loc['amount_rule', 'fp']} false alerts for {test.loc['amount_rule', 'tp']} fraud caught",
        f"({test.loc['random_forest', 'fp']} against {best['fp']} on test)",
        f"raises {test.loc['isolation_forest', 'fp']} false alerts on test",
        f"is {gap['gap']:.3f}, with an interval from {gap['gap_low']:.3f} to {gap['gap_high']:.3f}",
        f"false alerts rise to {val.loc['lightgbm + undersampling', 'fp']} on validation",
        f"Brier score on test ({best['brier']:.5f})",
        f"dummy model ({test.loc['dummy', 'brier']:.5f})",
        f"{missed['transactions']:.0f} frauds out of {frauds} are missed, for a total of {missed['total_amount']:,.0f}",
        f"The largest one, {missed['max_amount']:,.0f},",
        f"beyond position {missed['median_rank']:,.0f}",
        f"There are only {errors.loc['false alert', 'transactions']},",
        f"**Selected model: {pretty(name)}, without imbalance treatment, alert threshold {selection['threshold']:.4f}.**",
        f"({val.loc[leader, 'total_cost']:,.0f} against {val.loc[name, 'total_cost']:,.0f})",
        f"PR-AUC {best['pr_auc']:.3f}, 95% interval from {best['pr_auc_low']:.3f} to {best['pr_auc_high']:.3f}",
        f"{alerts} alerts, of which {best['tp']} are frauds: precision {best['precision']:.1%}, recall {best['recall']:.1%}",
        f"{best['fraud_amount_detected']:.1%} of the fraudulent amount",
        f"Total cost on test is {best['total_cost']:,.0f}, against {test.loc['dummy', 'total_cost']:,.0f}",
        f"({saving['dummy']:.0%} lower) and {test.loc['amount_rule', 'total_cost']:,.0f}",
        f"({saving['amount_rule']:.0%} lower)",
        f"reviewers open {alerts} files for {rows:,} transactions",
        f"they find {best['recall_top_k'] * frauds:.0f} frauds rather than {best['tp']}",
        f"XGBoost costs {sensitivity[1, 'xgboost']:,.0f} against {sensitivity[1, name]:,.0f}",
        f"{splits.loc['validation', 'frauds']} in validation and {frauds} in test",
    ]
    for candidate in val.index[val["strategy"] == "none"]:
        report.append(
            f"PR-AUC {val.loc[candidate, 'pr_auc']:.3f} on validation, {test.loc[candidate, 'pr_auc']:.3f} on test. "
            f"Total cost on test: {test.loc[candidate, 'total_cost']:,.0f}.")
        if pd.notna(search.loc[candidate, "cv_pr_auc"]):
            params = ", ".join(f"`{key}={value}`" for key, value in json.loads(search.loc[candidate, "params"]).items())
            report.append(f"{params}. Cross-validated PR-AUC: {search.loc[candidate, 'cv_pr_auc']:.3f}.")
    return {README: readme, MODEL_SELECTION: report}


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_numbers_in_the_text_match_the_reports(path):
    text = path.read_text(encoding="utf-8")
    outdated = [sentence for sentence in expected_sentences()[path] if sentence not in text]
    assert outdated == []
