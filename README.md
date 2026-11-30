# ML Project

RetinaLab is a Python project for training and evaluating grouped machine-learning models on retinal study data. The repository contains the implementation and web interface; clinical datasets, trained checkpoints, reports, and generated results are not included.

## Setup on Windows

Use Python 3.12. Obtain the project data through an authorized source, then place `Train.csv` and `test.csv` in this folder. To train:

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

Dataset files, model checkpoints, virtual environments, and generated results are ignored by Git. Do not publish data unless you have permission to share it.
