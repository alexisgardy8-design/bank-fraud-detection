"""Draw the figures and refresh the tables of the documents."""

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from src.data import ROOT
from src.evaluate import best_threshold
from src.models import STRATEGIES

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#b5b5b5", "#444444"
# One fixed colour per model family, used in every figure.
COLORS = {
    "logistic_regression": "#257de0", "random_forest": "#f47230", "xgboost": "#00b894",
    "lightgbm": "#f2a600", "isolation_forest": "#ee7fac",
}
LABELS = {
    "dummy": "Dummy", "amount_rule": "Amount rule", "logistic_regression": "Logistic regression",
    "random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
    "isolation_forest": "Isolation Forest", "class_weight": "class weights",
    "undersampling": "undersampling", "smote": "SMOTE",
}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ececec", "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def pretty(candidate):
    """Turn "lightgbm + smote" into "LightGBM + SMOTE"."""
    return " + ".join(LABELS[part] for part in candidate.split(" + "))


def save(fig, folder, name):
    """Write a figure to disk and free the memory."""
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)


def plot_pr_curves(splits, scores, metrics, folder):
    """Overlay the precision-recall curves of the five model families."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, split in zip(axes, ["validation", "test"]):
        pr_auc = metrics[metrics["split"] == split].set_index("candidate")["pr_auc"]
        for name, color in COLORS.items():
            precision, recall, _ = precision_recall_curve(splits[split]["Class"], scores[split][name])
            ax.plot(recall, precision, color=color, lw=2, label=f"{LABELS[name]} ({pr_auc[name]:.3f})")
        ax.set(title=split.capitalize(), xlabel="Recall (share of frauds found)", ylim=(0, 1.03))
        ax.legend(title="PR-AUC", loc=(0.05, 0.35))
    axes[0].set_ylabel("Precision (share of alerts that are frauds)")
    save(fig, folder, "pr_curves")


def plot_pr_auc_intervals(metrics, selected, folder):
    """Show every PR-AUC with its confidence interval, the selected model in colour."""
    validation = metrics[metrics["split"] == "validation"].sort_values("pr_auc")
    order = validation["candidate"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, sharex=True)
    for ax, split in zip(axes, ["validation", "test"]):
        part = metrics[metrics["split"] == split].set_index("candidate").loc[order]
        for i, (candidate, row) in enumerate(part.iterrows()):
            color = BLUE if candidate == selected else GREY
            ax.plot([row["pr_auc_low"], row["pr_auc_high"]], [i, i], color=color, lw=2)
            ax.plot(row["pr_auc"], i, "o", color=color, ms=8)
        ax.set(title=split.capitalize(), xlabel="PR-AUC with 95% interval")
    axes[0].set_yticks(range(len(order)), [pretty(name) for name in order])
    save(fig, folder, "pr_auc_intervals")


def plot_cost_by_threshold(splits, scores, selection, review_cost, folder):
    """Show how the total cost of the selected model changes with the threshold."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for split, color in (("validation", BLUE), ("test", ORANGE)):
        data = splits[split]
        _, curve = best_threshold(data["Class"], scores[split][selection["selected"]], data["Amount"], review_cost)
        shown = np.isfinite(curve["threshold"])
        ax.plot(curve["threshold"][shown], curve["cost"][shown], color=color, lw=2, label=split.capitalize())
        ax.axhline(curve["cost"][0], color=color, lw=1, alpha=0.5)
        ax.annotate(f"no alert ({split})", (1, curve["cost"][0]), xycoords=("axes fraction", "data"),
                    ha="right", va="bottom", fontsize=9)
    ax.axvline(selection["threshold"], color=INK, lw=1)
    ax.annotate(" chosen on validation", (selection["threshold"], 0.02), xycoords=("data", "axes fraction"), fontsize=9)
    ax.set(xscale="log", yscale="log", xlabel="Alert threshold on the model score (log scale)",
           ylabel="Total cost (log scale)", title=f"Total cost by threshold, {pretty(selection['selected'])}")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    save(fig, folder, "cost_by_threshold")


def plot_calibration(splits, scores, metrics, selected, n_bins, folder):
    """Compare predicted probabilities with observed fraud rates on the test set."""
    test = metrics[(metrics["split"] == "test") & metrics["brier"].notna()].set_index("candidate")
    names = [name for name in COLORS if name in test.index]
    names += [selected] if selected not in names else []
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.6), sharey=True)
    for ax, name in zip(axes, names):
        observed, predicted = calibration_curve(splits["test"]["Class"], scores["test"][name], n_bins=n_bins)
        ax.plot([0, 1], [0, 1], color=GREY, lw=1)
        ax.plot(predicted, observed, "o-", color=BLUE, lw=2, ms=8)
        ax.set_title(f"{pretty(name)}\nBrier {test.loc[name, 'brier']:.5f}", fontsize=10)
        ax.set_xlabel("Predicted probability")
    axes[0].set_ylabel("Observed fraud rate")
    save(fig, folder, "calibration")


def plot_cost_sensitivity(sensitivity, names, folder):
    """Show the test cost of a few models for several review costs."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for size, name in zip((14, 11, 8, 5), reversed(names)):  # smaller markers on top, so none is hidden
        part = sensitivity[sensitivity["candidate"] == name]
        color = COLORS.get(name.split(" + ")[0], GREY)
        ax.plot(part["review_cost"], part["test_cost"], "o-", color=color, lw=size / 3, ms=size, label=pretty(name))
    costs = sorted(sensitivity["review_cost"].unique())
    ax.set(xscale="log", xlabel="Assumed cost of reviewing one alert (log scale)", ylabel="Total cost on test",
           title="Cost on test, threshold chosen again on validation for each assumption", ylim=(0, None))
    ax.set_xticks(costs, [str(cost) for cost in costs])
    ax.minorticks_off()
    ax.legend()
    save(fig, folder, "cost_sensitivity")


def plot_shap(explanation, seed, folder):
    """Show the most influential features and the direction of their effect."""
    np.random.seed(seed)  # the plot spreads its points at random
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    save(plt.gcf(), folder, "shap_summary")


DOCUMENTS = [ROOT / "README.md", ROOT / "docs" / "MODEL_SELECTION.md"]

# Columns of the benchmark tables: metric in metrics.csv, header, format.
BENCHMARK_COLUMNS = [
    ("pr_auc", "PR-AUC", ".3f"), ("ci", "95% interval", ""), ("roc_auc", "ROC-AUC", ".3f"),
    ("precision", "Precision", ".3f"), ("recall", "Recall", ".3f"), ("f1", "F1", ".3f"),
    ("f2", "F2", ".3f"), ("mcc", "MCC", ".3f"), ("precision_top_k", "Precision top 100", ".2f"),
    ("recall_top_k", "Recall top 100", ".3f"), ("fraud_amount_detected", "Fraud amount found", ".1%"),
    ("total_cost", "Total cost", ",.0f"), ("brier", "Brier", ".5f"),
]
TIMING_COLUMNS = [
    ("tp", "Frauds caught", "d"), ("fn", "Frauds missed", "d"), ("fp", "False alerts", "d"),
    ("tn", "Correctly ignored", "d"), ("train_seconds", "Training (s)", ".1f"),
    ("predict_seconds", "Scoring (s)", ".2f"),
]
SHORT_COLUMNS = [column for column in BENCHMARK_COLUMNS
                 if column[0] in ("pr_auc", "ci", "precision", "recall", "recall_top_k", "total_cost")]


def markdown_table(headers, rows):
    """Build a Markdown table from strings."""
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def metrics_table(metrics, split, columns):
    """Table of one split, best validation PR-AUC first, selected model in bold."""
    order = metrics[metrics["split"] == "validation"].sort_values("pr_auc", ascending=False)["candidate"]
    part = metrics[metrics["split"] == split].set_index("candidate").loc[order]
    rows = []
    for candidate, row in part.iterrows():
        cells = [f"**{pretty(candidate)}**" if row["selected"] else pretty(candidate)]
        for metric, _, style in columns:
            if metric == "ci":
                cells.append(f"{row['pr_auc_low']:.3f} to {row['pr_auc_high']:.3f}")
            else:
                cells.append("n/a" if pd.isna(row[metric]) else format(row[metric], style))
        rows.append(cells)
    return markdown_table(["Model", *[header for _, header, _ in columns]], rows)


def frame_table(frame, headers, styles):
    """Table from a DataFrame, one format per column."""
    rows = [["n/a" if pd.isna(value) else format(value, style) for value, style in zip(row, styles)]
            for row in frame.itertuples(index=False)]
    return markdown_table(headers, rows)


def strategies_table(metrics):
    """Compare the imbalance strategies, validation and test side by side."""
    tested = metrics.loc[metrics["strategy"] != "none", "model"].unique()
    wide = metrics[metrics["model"].isin(tested)].pivot(
        index=["model", "strategy"], columns="split", values=["pr_auc", "total_cost"])
    rows = []
    for model in tested:
        for strategy in STRATEGIES:
            row = wide.loc[(model, strategy)]
            rows.append([
                LABELS[model], "None" if strategy == "none" else LABELS[strategy],
                f"{row['pr_auc', 'validation']:.3f}", f"{row['total_cost', 'validation']:,.0f}",
                f"{row['pr_auc', 'test']:.3f}", f"{row['total_cost', 'test']:,.0f}"])
    return markdown_table(
        ["Model", "Strategy", "Validation PR-AUC", "Validation cost", "Test PR-AUC", "Test cost"], rows)


def gaps_table(comparisons, split):
    """PR-AUC gaps between the reference model of a split and all the others."""
    part = comparisons[comparisons["split"] == split].copy()
    part["other"] = part["other"].map(pretty)
    part["clear_difference"] = part["clear_difference"].map({True: "yes", False: "no"})
    return frame_table(
        part[["other", "gap", "gap_low", "gap_high", "clear_difference"]],
        ["Compared with", "PR-AUC gap", "Low", "High", "Clear difference?"], ["", "+.3f", "+.3f", "+.3f", ""])


def sensitivity_table(sensitivity, metrics):
    """Test cost of every model for each assumed review cost."""
    order = metrics[metrics["split"] == "validation"].sort_values("pr_auc", ascending=False)["candidate"]
    wide = sensitivity.pivot(index="candidate", columns="review_cost", values="test_cost")
    wide = wide.loc[order].rename(index=pretty).reset_index()
    costs = wide.columns[1:]
    return frame_table(wide, ["Model", *[f"Review cost {cost}" for cost in costs]], ["", *[",.0f"] * len(costs)])


def make_tables():
    """Build every table of the documents from the files in reports/."""
    folder = ROOT / "reports"
    metrics = pd.read_csv(folder / "metrics.csv")
    comparisons = pd.read_csv(folder / "comparisons.csv")
    return {
        "splits": frame_table(
            pd.read_csv(folder / "splits.csv"),
            ["Part", "Transactions", "Frauds", "Fraud rate", "Fraud amount", "From hour", "To hour"],
            ["", ",d", "d", ".3%", ",.0f", ".1f", ".1f"]),
        "strategies": strategies_table(metrics),
        "validation": metrics_table(metrics, "validation", BENCHMARK_COLUMNS),
        "validation.counts": metrics_table(metrics, "validation", TIMING_COLUMNS),
        "validation.gaps": gaps_table(comparisons, "validation"),
        "test": metrics_table(metrics, "test", BENCHMARK_COLUMNS),
        "test.counts": metrics_table(metrics, "test", TIMING_COLUMNS),
        "test.gaps": gaps_table(comparisons, "test"),
        "test.short": metrics_table(metrics, "test", SHORT_COLUMNS),
        "errors": frame_table(
            pd.read_csv(folder / "error_analysis.csv"),
            ["Outcome", "Transactions", "Total amount", "Median amount", "Largest amount", "Median rank"],
            ["", "d", ",.2f", ",.2f", ",.2f", ",.0f"]),
        "shap": frame_table(
            pd.read_csv(folder / "shap_importance.csv").head(8),
            ["Feature", "Mean absolute SHAP", "Mean SHAP, caught frauds", "Mean SHAP, missed frauds"],
            ["", ".3f", "+.3f", "+.3f"]),
        "sensitivity": sensitivity_table(pd.read_csv(folder / "cost_sensitivity.csv"), metrics),
    }


def refresh_tables(text, tables):
    """Replace what sits between <!-- table: name --> and <!-- end --> by the current table."""
    return re.sub(
        r"(<!-- table: (.+?) -->\n).*?(\n<!-- end -->)",
        lambda match: match.group(1) + tables[match.group(2)] + match.group(3), text, flags=re.DOTALL)


def update_documents():
    """Refresh the tables of both documents. The text around them is left untouched."""
    tables = make_tables()
    for path in DOCUMENTS:
        text = refresh_tables(path.read_text(encoding="utf-8"), tables)
        path.write_text(text, encoding="utf-8", newline="\n")
