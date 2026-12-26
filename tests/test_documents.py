"""The numbers in the documents must be those of the generated reports."""

import json
import re

import pandas as pd
import pytest

from src.data import ROOT
from src.report import DOCUMENTS, collect_facts, pretty, render

METRICS = ROOT / "reports" / "metrics.csv"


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


@pytest.mark.parametrize("name", DOCUMENTS)
def test_document_is_up_to_date(name):
    assert DOCUMENTS[name].read_text(encoding="utf-8") == render(name, collect_facts())


@pytest.mark.parametrize("name", DOCUMENTS)
def test_benchmark_tables_match_metrics_csv(name):
    # Independent of the code that writes the tables: read them back from the Markdown.
    metrics = pd.read_csv(METRICS)
    metrics["label"] = metrics["candidate"].map(pretty)
    metrics = metrics.set_index(["split", "label"])
    checked = 0
    for section, model, row in table_rows(DOCUMENTS[name].read_text(encoding="utf-8"), "Model", "PR-AUC"):
        split = "validation" if "validation" in section else "test"
        assert split in section, "each benchmark table must sit under a validation or test heading"
        expected = metrics.loc[(split, model)]
        for header, column in {"PR-AUC": "pr_auc", "Precision": "precision", "Recall": "recall"}.items():
            assert float(row[header]) == pytest.approx(expected[column], abs=0.0005)
        assert float(row["Total cost"].replace(",", "")) == pytest.approx(expected["total_cost"], abs=0.5)
        checked += 1
    assert checked >= 7


def test_templates_contain_no_typed_metric():
    # A decimal such as 0.812 typed by hand in a template could become wrong later.
    for name in DOCUMENTS:
        template = (ROOT / "docs" / "templates" / name).read_text(encoding="utf-8")
        text = re.sub(r"\{\{.+?\}\}", "", template)
        assert re.findall(r"\b0\.\d{2,}\b", text) == []


def test_selected_model_is_the_same_everywhere():
    selection = json.loads((ROOT / "reports" / "selection.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(METRICS)
    assert metrics.loc[metrics["selected"], "candidate"].unique().tolist() == [selection["selected"]]
    for path in DOCUMENTS.values():
        assert pretty(selection["selected"]) in path.read_text(encoding="utf-8")
