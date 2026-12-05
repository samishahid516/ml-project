"""The column contract shared by preparation, training, testing, and the GUI."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GROUP = "ID"
TARGET = "grouped_VA"
SEED = 42

DEMOGRAPHICS = {
    "grouped_age": "Age group",
    "Gender": "Gender",
    "grouped_ethnicity": "Ethnicity group",
    "Eye": "Examined eye",
    "FirstTreatedEye": "First treated eye",
}
BIOMARKERS = {
    "Neurosensory": ("Neurosensory retina", "NSR"),
    "RPE": ("Retinal pigment epithelium", "RPE"),
    "IRF": ("Intraretinal fluid", "IRF"),
    "SRF": ("Subretinal fluid", "SRF"),
    "SHRM": ("Subretinal hyperreflective material", "SHRM"),
    "Drusenoid_PED": ("Drusenoid PED", "dPED"),
    "Serous_PED": ("Serous PED", "sPED"),
    "Fibrovascular_PED": ("Fibrovascular PED", "fvPED"),
}
DAYS = "DaysSinceBaseline"
NUMERIC = [DAYS, *BIOMARKERS]
CATEGORICAL = list(DEMOGRAPHICS)
FEATURES = [*NUMERIC, *CATEGORICAL]
COLUMNS = [GROUP, TARGET, *FEATURES]


def default_split_paths():
    preferred = (DATA_DIR / "Train.csv", DATA_DIR / "test.csv")
    if any(path.is_file() for path in preferred):
        return preferred
    return ROOT / "Train.csv", ROOT / "test.csv"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    frame = pd.read_csv(path, dtype="string", encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    missing_columns = sorted(set(COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Required columns missing from {path.name}: {', '.join(missing_columns)}")

    dropped_columns = [str(col) for col in frame.columns if col not in COLUMNS]
    frame = frame[COLUMNS].apply(lambda column: column.str.strip())
    frame = frame.replace(["", "NA", "N/A", "NaN", "nan", "NULL", "null", "None"], pd.NA)
    for name in NUMERIC:
        values = pd.to_numeric(frame[name], errors="coerce").astype(float)
        if ((~np.isfinite(values)) & frame[name].notna()).any():
            raise ValueError(f"{path.name} contains a nonnumeric or infinite value in {name}.")
        if name in BIOMARKERS and (values < 0).any():
            raise ValueError(f"{path.name} contains a negative voxel count in {name}.")
        frame[name] = values

    # sklearn's categorical imputer expects NumPy NaN in object columns.
    for name in CATEGORICAL:
        col = frame[name].astype(object)
        frame[name] = col.where(col.notna(), np.nan)

    return frame, dropped_columns


def clean_source(path):
    frame, excluded = read_csv(path)
    labeled = frame.dropna(subset=[GROUP, TARGET])
    usable = labeled.drop_duplicates().reset_index(drop=True)
    if usable.empty or usable[TARGET].nunique() < 2:
        raise ValueError("At least two labeled VA groups are needed.")
    audit = {
        "source_name": Path(path).name,
        "source_sha256": sha256_file(path),
        "source_rows": len(frame),
        "removed_missing_label_or_id": len(frame) - len(labeled),
        "removed_duplicate_rows": len(labeled) - len(usable),
        "usable_rows": len(usable),
        "unique_ids": int(usable[GROUP].nunique()),
        "ids_with_both_eye_values": int(usable.groupby(GROUP)["Eye"].nunique().gt(1).sum()),
        "ids_with_multiple_rows": int(usable.groupby(GROUP).size().gt(1).sum()),
        "excluded_columns": excluded,
        "features": FEATURES,
    }
    return usable, audit


def read_split(path):
    frame, _ = read_csv(path)
    if frame.empty or frame[[GROUP, TARGET]].isna().any().any():
        raise ValueError(f"{Path(path).name} must contain labeled records with their group IDs.")
    return frame


def split_summary(frame):
    return {
        "rows": len(frame),
        "ids": int(frame[GROUP].nunique()),
        "class_counts": {str(label): int(n) for label, n in frame[TARGET].value_counts().items()},
        "missing_counts": {name: int(n) for name, n in frame[FEATURES].isna().sum().items()},
    }


def verify_partitions(train, test):
    overlap = set(train[GROUP]) & set(test[GROUP])
    if overlap:
        raise ValueError(f"Group leakage: {len(overlap)} IDs occur in both partitions.")
    if set(train[TARGET]) != set(test[TARGET]):
        raise ValueError("Train and test must each contain all VA groups.")


def form_fields(train=None):
    fields = [
        {"name": key, "label": label, "group": "visit", "kind": "category"}
        for key, label in DEMOGRAPHICS.items()
    ]
    fields.append({"name": DAYS, "label": "Days since baseline", "group": "visit",
                   "kind": "number", "unit": "days"})
    fields.extend({"name": key, "label": label, "group": "oct", "kind": "number",
                   "unit": "voxels", "short": short} for key, (label, short) in BIOMARKERS.items())
    for field in fields:
        field["options"] = []
        field["example"] = None
        if train is None:
            continue
        values = train[field["name"]].dropna()
        if values.empty:
            continue
        if field["kind"] == "category":
            field["options"] = sorted(str(value) for value in values.unique())
            field["example"] = str(values.mode().iloc[0])
        else:
            field["example"] = float(values.median())
    return fields
