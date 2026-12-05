"""Feature preprocessing used by candidate model pipelines."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data import CATEGORICAL, NUMERIC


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
