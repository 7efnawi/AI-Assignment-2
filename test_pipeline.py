"""Automated verification suite for preprocessing, K-Means clustering, M5 comparison, and plots."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from main import (
    categorize_new_samples,
    compare_clustering_vs_classification,
    compare_scalers_kmeans,
    evaluate_k_range,
    map_clusters_to_species,
    profile_clusters,
)
from plots import generate_all_plots
from preprocessing import (
    FEATURE_COLS,
    TARGET_COL,
    audit_dataset,
    build_feature_representations,
    cap_outliers_iqr,
    load_or_create_iris_csv,
    remove_duplicates,
)


def test_load_and_audit(tmp_path):
    csv_path = tmp_path / "iris_dataset.csv"
    df = load_or_create_iris_csv(str(csv_path))

    assert csv_path.exists()
    assert df.shape == (150, 5)

    audit = audit_dataset(df)
    assert sum(audit["missing_counts"].values()) == 0
    assert audit["duplicate_count"] == 1
    assert audit["iqr_outliers"]["sepal_width"]["count"] > 0


def test_preprocessing_techniques(tmp_path):
    df = load_or_create_iris_csv(str(tmp_path / "iris_dataset.csv"))
    clean_df, removed = remove_duplicates(df)
    assert removed == 1
    assert len(clean_df) == 149

    X_capped, bounds = cap_outliers_iqr(clean_df[FEATURE_COLS])
    for col in FEATURE_COLS:
        assert (X_capped[col] >= bounds[col]["lower"] - 1e-9).all()
        assert (X_capped[col] <= bounds[col]["upper"] + 1e-9).all()

    reps = build_feature_representations(X_capped)
    std_arr = reps["arrays"]["StandardScaler"]
    minmax_arr = reps["arrays"]["MinMaxScaler"]

    assert np.all(np.isfinite(std_arr))
    assert np.all(np.isfinite(minmax_arr))
    assert np.all(np.abs(std_arr.mean(axis=0)) < 1e-6)
    assert np.all(np.abs(std_arr.std(axis=0) - 1.0) < 1e-2)
    assert minmax_arr.min() >= -1e-9
    assert minmax_arr.max() <= 1.0 + 1e-9
    assert reps["pca_variance"]["MinMaxScaler"].sum() > 0.90


def test_kmeans_model_and_new_samples(tmp_path):
    df = load_or_create_iris_csv(str(tmp_path / "iris_dataset.csv"))
    clean_df, _ = remove_duplicates(df)
    X_capped, _ = cap_outliers_iqr(clean_df[FEATURE_COLS])
    y_species = clean_df[TARGET_COL]
    reps = build_feature_representations(X_capped)

    k_df = evaluate_k_range(reps["arrays"]["MinMaxScaler"], k_values=range(2, 9))
    assert list(k_df["K"]) == list(range(2, 9))
    # WCSS must strictly decrease as K increases
    assert (k_df["Inertia"].diff().dropna() < 0).all()

    scaler_df, models_info = compare_scalers_kmeans(reps, y_species)
    primary = models_info["MinMaxScaler"]
    labels = primary["labels"]

    assert len(labels) == 149
    assert len(set(labels)) == 3
    primary_row = scaler_df[scaler_df["Representation"] == "MinMaxScaler"].iloc[0]
    assert primary_row["Silhouette"] > 0.45
    assert primary_row["ARI"] > 0.60

    mapping, mapped_preds, contingency = map_clusters_to_species(labels, y_species)
    assert len(mapping) == 3
    assert set(mapping.values()) == set(y_species.unique())
    assert contingency.values.sum() == 149
    assert len(mapped_preds) == 149

    profiles = profile_clusters(X_capped, labels, mapping, y_species)
    assert len(profiles) == 3
    assert profiles["Size"].sum() == 149

    new_preds = categorize_new_samples(
        reps["pipelines"]["MinMaxScaler"], primary["model"], mapping
    )
    assert len(new_preds) == 3
    assert set(new_preds["Mapped_Species"]) == {
        "Iris-setosa",
        "Iris-versicolor",
        "Iris-virginica",
    }


def test_clustering_vs_classification_comparison(tmp_path):
    df = load_or_create_iris_csv(str(tmp_path / "iris_dataset.csv"))
    clean_df, _ = remove_duplicates(df)
    X_capped, _ = cap_outliers_iqr(clean_df[FEATURE_COLS])
    y_species = clean_df[TARGET_COL]
    reps = build_feature_representations(X_capped)

    scaler_df, _ = compare_scalers_kmeans(reps, y_species)
    comp_df = compare_clustering_vs_classification(X_capped, y_species, scaler_df)

    sup_rows = comp_df[comp_df["Paradigm"] == "Supervised Classification"]
    assert len(sup_rows) == 2
    assert (sup_rows["CV_Accuracy"] > 0.90).all()


def test_plots_generated(tmp_path):
    df = load_or_create_iris_csv(str(tmp_path / "iris_dataset.csv"))
    clean_df, _ = remove_duplicates(df)
    X_raw_clean = clean_df[FEATURE_COLS]
    X_capped, _ = cap_outliers_iqr(X_raw_clean)
    y_species = clean_df[TARGET_COL]
    reps = build_feature_representations(X_capped)

    k_df = evaluate_k_range(reps["arrays"]["MinMaxScaler"], k_values=range(2, 9))
    scaler_df, models_info = compare_scalers_kmeans(reps, y_species)
    primary = models_info["MinMaxScaler"]
    mapping, _, contingency = map_clusters_to_species(primary["labels"], y_species)
    comp_df = compare_clustering_vs_classification(X_capped, y_species, scaler_df)

    out_dir = tmp_path / "plots"
    paths = generate_all_plots(
        X_raw=X_raw_clean,
        reps=reps,
        k_df=k_df,
        primary_info=primary,
        y_species=y_species,
        mapping=mapping,
        contingency_df=contingency,
        comparison_df=comp_df,
        output_dir=str(out_dir),
    )

    assert len(paths) == 6
    for p in paths:
        assert os.path.exists(p)
        assert os.path.getsize(p) > 10_000
