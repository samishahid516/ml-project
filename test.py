"""Evaluate the selected checkpoint on the untouched ID-disjoint test.csv."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from data import BIOMARKERS, FEATURES, GROUP, ROOT, SEED, TARGET, default_split_paths
from data import read_split, sha256_file
from data import verify_partitions, write_json
from visualize import plot_confusion, plot_per_class, plot_roc


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def scores_from_matrix(matrix):
    true_positives = np.diagonal(matrix, axis1=-2, axis2=-1)
    actual_total = matrix.sum(axis=-1)
    predicted_total = matrix.sum(axis=-2)
    return {
        "accuracy": divide(true_positives.sum(axis=-1), actual_total.sum(axis=-1)),
        "balanced_accuracy": divide(true_positives, actual_total).mean(axis=-1),
        "macro_precision": divide(true_positives, predicted_total).mean(axis=-1),
        "macro_recall": divide(true_positives, actual_total).mean(axis=-1),
        "macro_f1": divide(2 * true_positives, actual_total + predicted_total).mean(axis=-1),
        "weighted_f1": divide((divide(2 * true_positives, actual_total + predicted_total)
                                * actual_total).sum(axis=-1), actual_total.sum(axis=-1)),
    }


def cluster_intervals(y, predicted, groups, labels, repeats=1000):
    # Drawing one index resamples the entire sequence of visits for that ID.
    codes, unique = pd.factorize(groups, sort=True)
    categories = pd.Index(labels)
    group_matrices = np.zeros((len(unique), len(labels), len(labels)), dtype=np.int32)
    np.add.at(group_matrices, (codes, categories.get_indexer(y), categories.get_indexer(predicted)), 1)
    rng = np.random.default_rng(SEED + 2)
    draws = rng.integers(0, len(unique), size=(repeats, len(unique)))
    sampled = group_matrices[draws].sum(axis=1)
    scores = scores_from_matrix(sampled)
    return {name: np.quantile(scores[name], [0.025, 0.975]).tolist()
            for name in ["accuracy", "balanced_accuracy", "macro_precision",
                         "macro_recall", "macro_f1"]}


def evaluate(train_path, test_path, model_path, output_dir):
    train, test = read_split(train_path), read_split(test_path)
    verify_partitions(train, test)

    checkpoint = joblib.load(model_path)
    pipeline, info = checkpoint["pipeline"], checkpoint["metadata"]
    if info["train_sha256"] != sha256_file(train_path):
        raise ValueError("The checkpoint was fitted on a different Train.csv.")
    labels = info["classes"]
    if set(labels) != set(test[TARGET]):
        raise ValueError("The checkpoint classes disagree with test.csv.")
    if [str(label) for label in pipeline.classes_] != labels:
        raise ValueError("The checkpoint class order is inconsistent with its metadata.")
    y = test[TARGET].astype(str)
    with threadpool_limits(limits=4):
        predicted = pipeline.predict(test[FEATURES])
        probabilities = pipeline.predict_proba(test[FEATURES])

    cm = confusion_matrix(y, predicted, labels=labels)
    report = classification_report(y, predicted, labels=labels, zero_division=0, output_dict=True)
    per_class = [
        {"class": label, **report[label],
         "roc_auc": float(roc_auc_score(y.eq(label), probabilities[:, index]))}
        for index, label in enumerate(labels)
    ]
    scores = {name: float(value) for name, value in scores_from_matrix(cm).items()}
    scores["macro_roc_auc_ovr"] = float(
        roc_auc_score(y, probabilities, labels=labels, multi_class="ovr", average="macro")
    )
    intervals = cluster_intervals(y, predicted, test[GROUP], labels)
    has_oct = test[list(BIOMARKERS)].notna().any(axis=1).to_numpy()
    correct = y.to_numpy() == predicted
    oct_accuracy = {}
    for name, mask in [("with_oct", has_oct), ("without_oct", ~has_oct)]:
        rows = int(mask.sum())
        oct_accuracy[name] = {"rows": rows, "accuracy": float(correct[mask].mean()) if rows else None}
    metrics = {
        "model": info["model"],
        "test_rows": len(test),
        "test_ids": int(test[GROUP].nunique()),
        "overlapping_ids": 0,
        "scores": scores,
        "intervals_95_percent": intervals,
        "bootstrap_repeats": 1000,
        "per_class": per_class,
        "oct_accuracy": oct_accuracy,
        "classes": labels,
        "confusion_matrix": cm.tolist(),
        "checkpoint_sha256": sha256_file(model_path),
        "test_sha256": sha256_file(test_path),
    }
    results = output_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "test_metrics.json", metrics)
    pd.DataFrame(per_class).to_csv(results / "holdout_metrics_by_class.csv", index=False)
    pd.DataFrame(cm, index=labels, columns=labels).rename_axis("Actual group").to_csv(
        results / "holdout_confusion_matrix.csv"
    )
    plot_confusion(cm, labels, results)
    plot_per_class(per_class, results)
    plot_roc(y, probabilities, labels, results)
    print(f"{info['model']}  |  {len(test):,} held-out rows in {test[GROUP].nunique():,} groups")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                "macro_roc_auc_ovr", "balanced_accuracy"):
        if key in intervals:
            low, high = intervals[key]
            print(f"{key:18s} {scores[key]:.4f}  (95% group-bootstrap CI {low:.4f} to {high:.4f})")
        else:
            print(f"{key:18s} {scores[key]:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_train, default_test = default_split_paths()
    parser.add_argument("--train", type=Path, default=default_train)
    parser.add_argument("--test", type=Path, default=default_test)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "best_model.joblib")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    evaluate(args.train, args.test, args.model, args.output_dir)


if __name__ == "__main__":
    main()
