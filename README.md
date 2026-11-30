# ML Project

RetinaLab is a Python project for training and evaluating grouped machine-learning models on retinal study data. The repository contains the implementation, aggregate evaluation results, and web interface. Clinical datasets, trained checkpoints, and reports are not included.

## Setup on Windows

Use Python 3.12. Obtain the project data through an authorized source, then place `Train.csv` and `test.csv` in this folder. These data files are ignored by Git because they contain clinical and demographic information. To train:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

The training script writes the selected checkpoint to `models\best_model.joblib`. Evaluate it with:

```powershell
.\.venv\Scripts\python.exe test.py
```

Run the local inference interface with:

```powershell
.\.venv\Scripts\python.exe app.py
```

To create train/test splits from an authorized source dataset:

```powershell
.\.venv\Scripts\python.exe prepare_data.py --input .\path\to\authorized_dataset.csv
```

Dataset files, model checkpoints, and virtual environments are ignored by Git. Do not publish data unless you have permission to share it.

## Results

The `results/` folder contains aggregate grouped-validation and held-out evaluation metrics, tables, and plots. It does not contain individual-level records.

## GUI screenshots

The screenshots show the blank prediction workspace and aggregate model-performance page:

![Prediction workspace](screenshots/prediction-workspace.png)

![Model performance](screenshots/model-performance.png)
