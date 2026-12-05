"""Compare pipelines using grouped cross-validation and save the winner."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from data import CATEGORICAL, FEATURES, GROUP, NUMERIC, ROOT, SEED, TARGET, default_split_paths
from data import form_fields
from data import read_split, sha256_file, split_summary, write_json
from visualize import plot_cv, plot_eda


def preprocessing(linear=False):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True,
                                              keep_empty_features=True))]
    if linear:
        numeric_steps.extend([
            ("compress", FunctionTransformer(np.arcsinh, feature_names_out="one-to-one")),
            ("standardize", StandardScaler()),
        ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="(Missing)")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])


def candidates(jobs):
    return [
        ("Majority baseline", DummyClassifier(strategy="most_frequent"), False, {}),
        ("Naive Bayes", GaussianNB(), True,
         {"model__var_smoothing": [1e-9, 1e-6]}),
        ("Logistic regression", LogisticRegression(max_iter=800, random_state=SEED), True,
         {"model__C": [0.5, 2.0], "model__class_weight": [None, "balanced"]}),
        ("K-nearest neighbors", KNeighborsClassifier(n_jobs=jobs),
         True, {"model__n_neighbors": [5, 15]}),
        ("Decision tree", DecisionTreeClassifier(random_state=SEED), False,
         {"model__max_depth": [8, 16, None], "model__class_weight": [None, "balanced"]}),
        ("Linear support vector machine", CalibratedClassifierCV(
            estimator=LinearSVC(random_state=SEED, max_iter=5000), cv=3
        ), True, {"model__estimator__C": [0.5, 2.0]}),
        ("Random forest", RandomForestClassifier(n_estimators=128, random_state=SEED, n_jobs=jobs), False,
         [
             {"model__max_depth": [12], "model__min_samples_leaf": [16],
              "model__class_weight": [None, "balanced_subsample"]},
             {"model__max_depth": [20], "model__min_samples_leaf": [8],
              "model__class_weight": ["balanced_subsample"]},
         ]),
        ("Histogram gradient boosting", HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=180, early_stopping=False, random_state=SEED), False,
         [
             {"model__max_leaf_nodes": [15], "model__min_samples_leaf": [35],
              "model__class_weight": [None, "balanced"]},
             {"model__max_leaf_nodes": [31], "model__min_samples_leaf": [40],
              "model__class_weight": [None, "balanced"]},
         ]),
    ]


def grouped_folds(train, labels):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    folds = list(splitter.split(train, train[TARGET], groups=train[GROUP]))
    fold_audit = []
    for number, (fit_index, val_index) in enumerate(folds, start=1):
        fit, val = train.iloc[fit_index], train.iloc[val_index]
        if set(fit[TARGET]) != set(labels) or set(val[TARGET]) != set(labels):
            raise ValueError("Each cross-validation fold must have all VA classes on both sides.")
        shared = set(fit[GROUP]) & set(val[GROUP])
        if shared:
            raise ValueError(f"{len(shared)} IDs overlap in cross-validation fold {number}.")
        fold_audit.append({"fold": number, "validation": split_summary(val), "shared_ids": 0})
    return folds, fold_audit


def cv_record(result, index, name):
    return {
        "model": name,
        "macro_f1": float(result["mean_test_macro_f1"][index]),
        "macro_f1_sd": float(result["std_test_macro_f1"][index]),
        "balanced_accuracy": float(result["mean_test_balanced_accuracy"][index]),
        "accuracy": float(result["mean_test_accuracy"][index]),
        "parameters": result["params"][index],
    }


def best_index(results):
    return max(range(len(results["params"])), key=lambda index: (
        results["mean_test_macro_f1"][index], results["mean_test_balanced_accuracy"][index]
    ))


def train_models(train_path, output_dir, jobs=4):
    train = read_split(train_path)
    X, y = train[FEATURES], train[TARGET].astype(str)
    labels = sorted(y.unique())
    folds, fold_audit = grouped_folds(train, labels)
    scoring = {
        "macro_f1": make_scorer(f1_score, average="macro", labels=labels, pos_label=None,
                                zero_division=0),
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
    }
    results = output_dir / "results"
    results.mkdir(parents=True, exist_ok=True)

    all_configs, ranked = [], []
    best_pipeline, winner = None, None
    with threadpool_limits(limits=jobs):
        for name, model, is_linear, grid in candidates(jobs):
            pipeline = Pipeline([("prepare", preprocessing(is_linear)), ("model", model)])
            search = GridSearchCV(pipeline, grid, scoring=scoring, refit=best_index,
                                  cv=folds, n_jobs=1, error_score="raise")
            search.fit(X, y)
            row = cv_record(search.cv_results_, search.best_index_, name)
            ranked.append(row)
            for index in range(len(search.cv_results_["params"])):
                config = cv_record(search.cv_results_, index, name)
                for fold_number in range(len(folds)):
                    config[f"fold_{fold_number + 1}_macro_f1"] = float(
                        search.cv_results_[f"split{fold_number}_test_macro_f1"][index]
                    )
                all_configs.append(config)
            print(f"{name:28s}  grouped CV macro-F1 {row['macro_f1']:.4f}", flush=True)
            if winner is None or ((row["macro_f1"], row["balanced_accuracy"]) >
                                  (winner["macro_f1"], winner["balanced_accuracy"])):
                winner = row
                best_pipeline = search.best_estimator_

    ranked.sort(key=lambda row: (row["macro_f1"], row["balanced_accuracy"]), reverse=True)
    selection = {
        "selected_model": winner["model"],
        "selection_metric": "mean grouped CV macro-F1",
        "fold_count": len(folds),
        "cv_seed": SEED + 1,
        "fold_audit": fold_audit,
        "comparison": ranked,
    }
    metadata = {
        "model": winner["model"],
        "classes": [str(label) for label in best_pipeline.classes_],
        "features": FEATURES,
        "fields": form_fields(train),
        "sklearn_version": sklearn.__version__,
        "train_sha256": sha256_file(train_path),
        "cv": selection,
    }
    model_path = output_dir / "models" / "best_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_suffix(".tmp")
    joblib.dump({"pipeline": best_pipeline, "metadata": metadata}, temporary, compress=("xz", 3))
    temporary.replace(model_path)
    write_json(results / "model_selection.json", selection)
    pd.DataFrame(ranked).to_csv(results / "cv_comparison.csv", index=False)
    pd.DataFrame(all_configs).to_csv(results / "cv_search.csv", index=False)
    plot_eda(train, results)
    plot_cv(ranked, results)
    print(f"Selected {winner['model']}. Checkpoint: {model_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_train, _ = default_split_paths()
    parser.add_argument("--train", type=Path, default=default_train)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    train_models(args.train, args.output_dir, args.jobs)


if __name__ == "__main__":
    main()
