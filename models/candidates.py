"""Candidate classifiers and their grouped-CV search spaces."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from data import SEED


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
