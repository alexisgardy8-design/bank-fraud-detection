"""Run the whole project: data, models, benchmark, explanations and documents.

python main.py           full run
python main.py --reuse   skip training and reuse models/trained.joblib (same settings only)
"""

import argparse
import json

import joblib
import pandas as pd

from src.data import ROOT, describe_splits, drop_duplicates, load_raw, load_settings, split_by_time
from src.evaluate import (
    best_threshold,
    bootstrap_pr_auc,
    choose_model,
    compare_to,
    compute_metrics,
    interval,
    total_cost,
)
from src.explain import error_table, explain_model, label_outcomes, shap_table
from src.features import make_features
from src.models import (
    MODELS,
    STRATEGIES,
    TREE_MODELS,
    fit_timed,
    has_probability,
    make_baselines,
    pr_auc_scorer,
    score_timed,
    tune,
)
from src.report import (
    COLORS,
    plot_calibration,
    plot_cost_by_threshold,
    plot_cost_sensitivity,
    plot_pr_auc_intervals,
    plot_pr_curves,
    plot_shap,
    update_documents,
)

REPORTS = ROOT / "reports"
TRAINED = ROOT / "models" / "trained.joblib"


def train_everything(splits, settings):
    """Train baselines, tuned models and imbalance strategies on the training period.

    Returns one entry per candidate, named "model" or "model + strategy".
    """
    X, y = make_features(splits["train"]), splits["train"]["Class"]
    X_val, y_val = make_features(splits["validation"]), splits["validation"]["Class"]
    trained = {}

    def add(name, strategy, model, cv_score=None, params=None):
        model, seconds = fit_timed(model, X, y)
        label = name if strategy == "none" else f"{name} + {strategy}"
        trained[label] = {
            "model": name, "strategy": strategy, "fitted": model,
            "cv_pr_auc": cv_score, "params": params or {}, "train_seconds": seconds,
            "validation_pr_auc": pr_auc_scorer(model, X_val, y_val),
        }
        print(f"  {label:40s} validation PR-AUC {trained[label]['validation_pr_auc']:.4f}", flush=True)

    for name, model in make_baselines().items():
        add(name, "none", model)
    for name in MODELS:
        add(name, "none", *tune(name, "none", X, y, settings))

    best_tree = max(TREE_MODELS, key=lambda name: trained[name]["validation_pr_auc"])
    for name in ("logistic_regression", best_tree):
        for strategy in STRATEGIES[1:]:
            add(name, strategy, *tune(name, strategy, X, y, settings))
    return trained


def evaluate_split(split_name, split, trained, thresholds, settings):
    """Score one split with every model, at thresholds chosen beforehand."""
    X, y, amounts = make_features(split), split["Class"], split["Amount"]
    business = settings["business"]
    scores, rows = {}, []
    for label, entry in trained.items():
        scores[label], seconds = score_timed(entry["fitted"], X)
        if thresholds.get(label) is None:  # validation: this is where thresholds are chosen
            thresholds[label], _ = best_threshold(y, scores[label], amounts, business["review_cost"])
        rows.append({
            "split": split_name, "candidate": label,
            "model": entry["model"], "strategy": entry["strategy"],
            **compute_metrics(y, scores[label], amounts, thresholds[label], business["review_cost"],
                              business["top_k"], settings["seed"], has_probability(entry["fitted"])),
            "train_seconds": entry["train_seconds"], "predict_seconds": seconds,
        })
    draws = bootstrap_pr_auc(y, scores, settings["bootstrap"]["n_draws"], settings["seed"])
    for row in rows:
        row["pr_auc_low"], row["pr_auc_high"] = interval(
            draws[row["candidate"]], settings["bootstrap"]["confidence"])
    return pd.DataFrame(rows), scores, draws


def cost_sensitivity(splits, scores, settings):
    """Redo the threshold choice for several review costs, still on validation only."""
    validation, test = splits["validation"], splits["test"]
    rows = []
    for review_cost in settings["business"]["review_cost_sensitivity"]:
        for label in scores["validation"]:
            threshold, curve = best_threshold(
                validation["Class"], scores["validation"][label], validation["Amount"], review_cost)
            alerts = (scores["test"][label] >= threshold).astype(int)
            rows.append({
                "review_cost": review_cost, "candidate": label, "threshold": threshold,
                "validation_cost": curve["cost"].min(), "test_alerts": int(alerts.sum()),
                "test_cost": total_cost(test["Class"], alerts, test["Amount"], review_cost),
            })
    return pd.DataFrame(rows)


def run_benchmark(splits, trained, settings):
    """Choose on validation, write the choice down, then open the test set once."""
    confidence = settings["bootstrap"]["confidence"]
    thresholds = {}
    validation, val_scores, val_draws = evaluate_split(
        "validation", splits["validation"], trained, thresholds, settings)
    pr_auc = dict(zip(validation["candidate"], validation["pr_auc"]))
    leader = max(pr_auc, key=pr_auc.get)
    val_gaps = compare_to(leader, pr_auc, val_draws, confidence)
    ranks = settings["complexity"]
    complexity = {label: (ranks["model"][entry["model"]], ranks["strategy"][entry["strategy"]])
                  for label, entry in trained.items()}
    selected = choose_model(pr_auc, val_gaps, complexity)
    selection = {"leader": leader, "selected": selected, "threshold": thresholds[selected]}
    (REPORTS / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"  best on validation: {leader}, selected: {selected}", flush=True)

    # From here on nothing is chosen any more: the test set only measures.
    test, test_scores, test_draws = evaluate_split("test", splits["test"], trained, thresholds, settings)
    test_gaps = compare_to(selected, dict(zip(test["candidate"], test["pr_auc"])), test_draws, confidence)

    metrics = pd.concat([validation, test], ignore_index=True)
    metrics["selected"] = metrics["candidate"] == selected
    metrics.to_csv(REPORTS / "metrics.csv", index=False)
    pd.concat([pd.DataFrame(val_gaps).assign(split="validation"),
               pd.DataFrame(test_gaps).assign(split="test")]).to_csv(REPORTS / "comparisons.csv", index=False)
    scores = {"validation": val_scores, "test": test_scores}
    cost_sensitivity(splits, scores, settings).to_csv(REPORTS / "cost_sensitivity.csv", index=False)
    return metrics, scores, selection


def draw_figures(splits, scores, metrics, selection, settings):
    """Draw the benchmark figures in reports/figures."""
    folder, selected = REPORTS / "figures", selection["selected"]
    plot_pr_curves(splits, scores, metrics, folder)
    plot_pr_auc_intervals(metrics, selected, folder)
    plot_cost_by_threshold(splits, scores, selection, settings["business"]["review_cost"], folder)
    plot_calibration(splits, scores, metrics, selected, settings["calibration_bins"], folder)
    names = [name for name in COLORS if name != "isolation_forest"]
    plot_cost_sensitivity(pd.read_csv(REPORTS / "cost_sensitivity.csv"), names, folder)


def explain_selected(splits, trained, scores, selection, settings):
    """Save the SHAP values and the error analysis of the selected model."""
    test, name = splits["test"], selection["selected"]
    outcome = label_outcomes(test["Class"], scores["test"][name], selection["threshold"])
    error_table(test, scores["test"][name], outcome).to_csv(REPORTS / "error_analysis.csv", index=False)
    explanation, rows = explain_model(trained[name]["fitted"], splits["train"], test, settings)
    shap_table(explanation, rows, outcome).to_csv(REPORTS / "shap_importance.csv", index=False)
    plot_shap(explanation, settings["seed"], REPORTS / "figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--reuse", action="store_true", help="reuse the trained models")
    reuse = parser.parse_args().reuse
    settings = load_settings()
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)

    print("1. Data", flush=True)
    df, duplicates = drop_duplicates(load_raw(settings))
    (REPORTS / "duplicates.json").write_text(json.dumps(duplicates, indent=2), encoding="utf-8")
    splits = split_by_time(df, settings["split"]["train"], settings["split"]["validation"])
    summary = describe_splits(splits)
    summary.to_csv(REPORTS / "splits.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)

    print("2. Training", flush=True)
    if reuse:
        trained = joblib.load(TRAINED)
    else:
        trained = train_everything(splits, settings)
        TRAINED.parent.mkdir(exist_ok=True)
        joblib.dump(trained, TRAINED)
    pd.DataFrame([{"candidate": label, "cv_pr_auc": entry["cv_pr_auc"], "params": json.dumps(entry["params"])}
                  for label, entry in trained.items()]).to_csv(REPORTS / "hyperparameters.csv", index=False)

    print("3. Benchmark", flush=True)
    metrics, scores, selection = run_benchmark(splits, trained, settings)
    print(metrics[["split", "candidate", "pr_auc", "total_cost"]].to_string(index=False), flush=True)
    draw_figures(splits, scores, metrics, selection, settings)

    print("4. Explanations", flush=True)
    explain_selected(splits, trained, scores, selection, settings)

    print("5. Documents", flush=True)
    update_documents()


if __name__ == "__main__":
    main()
