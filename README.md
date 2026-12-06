# ML Project

RetinaLab is a Python project for training and evaluating grouped machine-learning models on retinal study data. It uses patient-ID-disjoint splits and grouped cross-validation, creates exploratory plots, saves the selected preprocessing-and-model pipeline, evaluates it on a held-out test set, and provides a local browser-based prediction interface. The IEEE Access double-column report is `IEEE_ML_Project_Report.pdf`; the clinical dataset and trained checkpoint are not included.

## Project structure

```text
ml-project/
├── data/
│   ├── dataset.csv             # local source dataset (ignored by Git)
│   ├── Train.csv               # generated training split (ignored by Git)
│   └── test.csv                # generated holdout split (ignored by Git)
├── models/
│   ├── __init__.py             # public model helpers
│   ├── candidates.py           # classifier definitions and tuning grids
│   ├── preprocessing.py        # imputation, encoding, and scaling
│   └── best_model.joblib       # generated checkpoint (ignored by Git)
├── results/                    # metrics, tables, and figures
├── screenshots/                # prediction and model-performance GUI captures
├── IEEE_ML_Project_Report.pdf  # IEEE Access double-column report
├── web/                        # browser GUI assets
├── app.py                      # local GUI server
├── data.py                     # shared schema and dataset utilities
├── prepare_data.py             # clean source data and create grouped splits
├── train.py                    # grouped CV, model selection, checkpoint saving
├── test.py                     # held-out evaluation
└── visualize.py                # EDA and evaluation figures
```

The IEEE Access report includes the model-performance GUI screenshot as
Fig. 10. Its cover uses a generic author label in the GitHub copy.

The source implementation, including `train.py`, `test.py`, and `prepare_data.py`, is tracked in Git. Patient-level `data\Train.csv` and `data\test.csv`, the source dataset, and the fitted `models\best_model.joblib` checkpoint are intentionally excluded: the CSVs contain patient-level clinical/demographic data, and the checkpoint is derived from that private data. Generate the splits locally with `prepare_data.py`, then create the checkpoint with `train.py`. Root-level `Train.csv` and `test.csv` remain supported for older local setups.

## Setup on Windows

Use Python 3.12 and install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Obtain the original dataset through an authorized source and save it as `data\dataset.csv`. The `data\` folder is ignored by Git because the source and split files contain clinical and demographic information. Create the split with:

```powershell
.\.venv\Scripts\python.exe prepare_data.py
```

The preparation step removes exact duplicate rows and records missing the patient ID or VA target, then uses `GroupShuffleSplit` to create `data\Train.csv` and `data\test.csv`. The split targets 80% of patient IDs for training and 20% for testing; because patients can have different numbers of records, the row counts may not be exactly 80/20. It verifies there are no shared IDs and that every VA group appears in both sets. The audit is saved to `results\data_summary.json`.

The training and evaluation scripts use both split files from `data\` when either one exists there. If neither exists, they continue to support the repository's existing root-level `Train.csv` and `test.csv` files. Train and tune the models using:

```powershell
.\.venv\Scripts\python.exe train.py
```

The requested six core model families—Naive Bayes, logistic regression, K-nearest neighbors, decision tree, support vector machine, and random forest—are included. The project also retains histogram gradient boosting and a majority-class baseline, for eight candidates total. Five-fold `StratifiedGroupKFold` selects the winner by mean grouped cross-validation macro-F1. Missing values are imputed, categorical features are one-hot encoded, and numeric inputs are scaled where appropriate. The selected estimator and fitted preprocessing are saved together in `models\best_model.joblib`.

Training EDA figures are generated from the training partition and saved under `results\`:

- `class_distribution.png` — record counts by VA group.
- `missing_values.png` — missing-value percentages by feature.
- `correlation_heatmap.png` — Spearman correlations among numeric features and the ordinal VA-group rank (`0-35` through `ge70`).
- `histograms.png` — distributions of days since baseline and selected OCT biomarkers; biomarker counts use `log10(1 + count)` for readability.
- `boxplots.png` — selected OCT biomarker values by VA group, also shown on the `log10(1 + count)` scale.
- `grouped_cv_comparison.png` — grouped validation macro-F1 for the candidate models.

Evaluate the selected model on the untouched, ID-disjoint holdout with:

```powershell
.\.venv\Scripts\python.exe test.py
```

Evaluation includes accuracy, macro precision/recall/F1, per-class scores, group-bootstrap confidence intervals, a confusion matrix, per-class metrics, and one-vs-rest ROC curves. These figures are also saved under `results\`. Run the local inference interface with:

```powershell
.\.venv\Scripts\python.exe app.py
```

The GUI runs locally in a browser and accepts patient/visit details and retinal measurements. It displays the predicted `grouped_VA`, class scores, and held-out model performance.

Dataset files, model checkpoints, and virtual environments are ignored by Git. Do not publish data unless you have permission to share it.

## Results

The `results/` folder contains grouped-validation and held-out evaluation metrics, tables, and figures. It does not contain individual-level records.

## GUI screenshots

The refreshed screenshots show the blank prediction workspace and model-performance page for the current 27,641-row, 672-patient holdout:

![Prediction workspace](screenshots/prediction-workspace.png)

![Model performance](screenshots/model-performance.png)
