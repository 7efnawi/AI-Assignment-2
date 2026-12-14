"""Dataset loading, auditing, and preprocessing utilities for Iris clustering."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURE_COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COL = "species"
SPECIES_NAMES = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica",
}


def load_or_create_iris_csv(csv_path="iris_dataset.csv") -> pd.DataFrame:
    """Load the Iris CSV if present, otherwise export the UCI Iris dataset to CSV."""
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    iris = load_iris(as_frame=True)
    df = iris.data.copy()
    df.columns = FEATURE_COLS
    df[TARGET_COL] = iris.target.map(SPECIES_NAMES)
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def audit_dataset(df: pd.DataFrame) -> dict:
    """Inspect shape, missing values, exact duplicates, IQR outliers, and summary stats."""
    dup_mask = df.duplicated(keep="first")
    iqr_outliers = {}
    for col in FEATURE_COLS:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_vals = df.loc[(df[col] < lower) | (df[col] > upper), col].tolist()
        iqr_outliers[col] = {
            "q1": round(q1, 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "lower": round(lower, 3),
            "upper": round(upper, 3),
            "count": len(outlier_vals),
            "values": [round(float(v), 3) for v in outlier_vals],
        }

    return {
        "shape": df.shape,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "duplicate_count": int(dup_mask.sum()),
        "duplicate_indices": df.index[dup_mask].tolist(),
        "iqr_outliers": iqr_outliers,
        "describe_table": df[FEATURE_COLS].describe().round(3),
    }


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows while preserving the first occurrence."""
    before = len(df)
    clean_df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return clean_df, before - len(clean_df)


def cap_outliers_iqr(X: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Winsorize numeric features to their [Q1 - 1.5*IQR, Q3 + 1.5*IQR] bounds."""
    capped = X.copy()
    bounds = {}
    for col in FEATURE_COLS:
        q1 = float(capped[col].quantile(0.25))
        q3 = float(capped[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        capped_count = int(((capped[col] < lower) | (capped[col] > upper)).sum())
        capped[col] = capped[col].clip(lower=lower, upper=upper)
        bounds[col] = {
            "lower": round(lower, 3),
            "upper": round(upper, 3),
            "capped_count": capped_count,
        }
    return capped, bounds


def build_feature_representations(X_clean: pd.DataFrame) -> dict:
    """Fit Unscaled, StandardScaler, and MinMaxScaler pipelines plus 2D PCA projections."""
    pipelines = {
        "Unscaled": Pipeline([("imputer", SimpleImputer(strategy="median"))]),
        "StandardScaler": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        "MinMaxScaler": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]),
    }

    arrays = {}
    for name, pipe in pipelines.items():
        arrays[name] = pipe.fit_transform(X_clean)

    pca_models = {}
    pca_arrays = {}
    pca_variance = {}
    for name in ("StandardScaler", "MinMaxScaler"):
        pca = PCA(n_components=2, random_state=42)
        pca_arrays[name] = pca.fit_transform(arrays[name])
        pca_models[name] = pca
        pca_variance[name] = np.round(pca.explained_variance_ratio_, 4)

    return {
        "pipelines": pipelines,
        "arrays": arrays,
        "pca_models": pca_models,
        "pca_arrays": pca_arrays,
        "pca_variance": pca_variance,
    }
