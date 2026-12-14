"""Main pipeline for AI Assignment 2: Preprocessing (M6), K-Means (D3), and Comparison (M5)."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def map_clusters_to_species(cluster_labels, true_species) -> tuple[dict, np.ndarray, pd.DataFrame]:
    """Map cluster IDs to true species via Hungarian matching strictly for post-hoc evaluation."""
    contingency_df = pd.crosstab(
        pd.Series(cluster_labels, name="Cluster"),
        pd.Series(np.asarray(true_species), name="Species"),
    )
    row_ind, col_ind = linear_sum_assignment(-contingency_df.values)
    mapping = {
        int(contingency_df.index[r]): str(contingency_df.columns[c])
        for r, c in zip(row_ind, col_ind)
    }
    mapped_preds = np.array([mapping[int(cid)] for cid in cluster_labels])
    return mapping, mapped_preds, contingency_df


def evaluate_k_range(X_scaled: np.ndarray, k_values=range(2, 9)) -> pd.DataFrame:
    """Evaluate K-Means across candidate K values using internal clustering indices."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        rows.append({
            "K": int(k),
            "Inertia": round(float(km.inertia_), 3),
            "Silhouette": round(float(metrics.silhouette_score(X_scaled, labels)), 4),
            "Davies_Bouldin": round(float(metrics.davies_bouldin_score(X_scaled, labels)), 4),
            "Calinski_Harabasz": round(float(metrics.calinski_harabasz_score(X_scaled, labels)), 2),
        })
    return pd.DataFrame(rows)


def compare_scalers_kmeans(representations: dict, y_species: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Compare K=3 K-Means performance across Unscaled, StandardScaler, and MinMaxScaler."""
    rows = []
    models_info = {}
    for rep_name in ("Unscaled", "StandardScaler", "MinMaxScaler"):
        X_rep = representations["arrays"][rep_name]
        km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_rep)
        mapping, mapped_preds, contingency_df = map_clusters_to_species(labels, y_species)

        sil = float(metrics.silhouette_score(X_rep, labels))
        db = float(metrics.davies_bouldin_score(X_rep, labels))
        ari = float(metrics.adjusted_rand_score(y_species, labels))
        nmi = float(metrics.normalized_mutual_info_score(y_species, labels))
        acc = float(metrics.accuracy_score(y_species, mapped_preds))
        f1 = float(metrics.f1_score(y_species, mapped_preds, average="macro"))

        rows.append({
            "Representation": rep_name,
            "Inertia": round(float(km.inertia_), 3),
            "Silhouette": round(sil, 4),
            "Davies_Bouldin": round(db, 4),
            "ARI": round(ari, 4),
            "NMI": round(nmi, 4),
            "Mapped_Accuracy": round(acc, 4),
            "Macro_F1": round(f1, 4),
        })
        models_info[rep_name] = {
            "model": km,
            "labels": labels,
            "mapping": mapping,
            "mapped_preds": mapped_preds,
            "contingency": contingency_df,
            "ari": ari,
            "nmi": nmi,
            "silhouette": sil,
            "mapped_acc": acc,
            "macro_f1": f1,
        }

    return pd.DataFrame(rows), models_info


def profile_clusters(
    X_orig_clean: pd.DataFrame,
    cluster_labels: np.ndarray,
    mapping: dict,
    true_species: pd.Series,
) -> pd.DataFrame:
    """Summarize each cluster's size, original-scale centroid means, and species purity."""
    df_prof = X_orig_clean.copy()
    df_prof["Cluster"] = cluster_labels
    df_prof["Species"] = np.asarray(true_species)

    rows = []
    for cid in sorted(mapping.keys()):
        sub = df_prof[df_prof["Cluster"] == cid]
        dominant = sub["Species"].value_counts().idxmax()
        dominant_cnt = int((sub["Species"] == dominant).sum())
        purity = (dominant_cnt / len(sub)) * 100.0
        rows.append({
            "Cluster": int(cid),
            "Assigned_Label": mapping[cid],
            "Size": int(len(sub)),
            "Sepal_Length_Mean": round(float(sub["sepal_length"].mean()), 2),
            "Sepal_Width_Mean": round(float(sub["sepal_width"].mean()), 2),
            "Petal_Length_Mean": round(float(sub["petal_length"].mean()), 2),
            "Petal_Width_Mean": round(float(sub["petal_width"].mean()), 2),
            "Dominant_Species": dominant,
            "Purity_%": round(purity, 1),
        })
    return pd.DataFrame(rows)


def categorize_new_samples(pipeline, kmeans_model, mapping: dict) -> pd.DataFrame:
    """Categorize 3 unseen Iris flower specimens using the fitted MinMaxScaler + KMeans model."""
    samples = pd.DataFrame(
        [
            {"Sample": "Specimen A (Short/Narrow Petal)", "sepal_length": 5.0, "sepal_width": 3.4, "petal_length": 1.5, "petal_width": 0.2},
            {"Sample": "Specimen B (Medium Petal)", "sepal_length": 5.9, "sepal_width": 2.8, "petal_length": 4.3, "petal_width": 1.3},
            {"Sample": "Specimen C (Long/Wide Petal)", "sepal_length": 6.7, "sepal_width": 3.1, "petal_length": 5.6, "petal_width": 2.2},
        ]
    )
    X_new = pipeline.transform(samples[FEATURE_COLS])
    dists = kmeans_model.transform(X_new)
    cids = kmeans_model.predict(X_new)

    samples["Cluster_ID"] = cids
    samples["Mapped_Species"] = [mapping[int(c)] for c in cids]
    samples["Dist_to_Assigned_Centroid"] = [round(float(dists[i, c]), 4) for i, c in enumerate(cids)]
    return samples


def compare_clustering_vs_classification(
    X_clean: pd.DataFrame, y_species: pd.Series, scaler_df: pd.DataFrame
) -> pd.DataFrame:
    """M5: Compare Unsupervised K-Means against Supervised Logistic Regression and KNN."""
    rows = []
    for rep_name, label in [("MinMaxScaler", "K-Means (MinMaxScaler)"), ("StandardScaler", "K-Means (StandardScaler)")]:
        r = scaler_df.loc[scaler_df["Representation"] == rep_name].iloc[0]
        rows.append({
            "Model": label,
            "Paradigm": "Unsupervised Clustering",
            "Uses_Labels": "No",
            "CV_Accuracy": "-",
            "Test_or_Aligned_Accuracy": round(float(r["Mapped_Accuracy"]), 4),
            "F1_Macro": round(float(r["Macro_F1"]), 4),
            "ARI": round(float(r["ARI"]), 4),
            "Silhouette": round(float(r["Silhouette"]), 4),
        })

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_species, test_size=0.2, stratify=y_species, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "KNN Classifier (k=5)": KNeighborsClassifier(n_neighbors=5),
    }
    for name, clf in classifiers.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", clf),
        ])
        cv_acc = float(np.mean(cross_val_score(pipe, X_clean, y_species, cv=cv, scoring="accuracy")))
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_acc = float(metrics.accuracy_score(y_test, y_pred))
        f1 = float(metrics.f1_score(y_test, y_pred, average="macro"))
        ari = float(metrics.adjusted_rand_score(y_test, y_pred))
        rows.append({
            "Model": name,
            "Paradigm": "Supervised Classification",
            "Uses_Labels": "Yes",
            "CV_Accuracy": round(cv_acc, 4),
            "Test_or_Aligned_Accuracy": round(test_acc, 4),
            "F1_Macro": round(f1, 4),
            "ARI": round(ari, 4),
            "Silhouette": "-",
        })

    return pd.DataFrame(rows)


def main() -> None:
    df_raw = load_or_create_iris_csv("iris_dataset.csv")
    audit = audit_dataset(df_raw)

    clean_df, dup_removed = remove_duplicates(df_raw)
    X_raw_clean = clean_df[FEATURE_COLS]
    y_species = clean_df[TARGET_COL]

    X_capped, bounds = cap_outliers_iqr(X_raw_clean)
    reps = build_feature_representations(X_capped)

    k_df = evaluate_k_range(reps["arrays"]["MinMaxScaler"], k_values=range(2, 9))
    scaler_df, models_info = compare_scalers_kmeans(reps, y_species)
    primary = models_info["MinMaxScaler"]

    profiles_df = profile_clusters(X_capped, primary["labels"], primary["mapping"], y_species)
    new_samples_df = categorize_new_samples(
        reps["pipelines"]["MinMaxScaler"], primary["model"], primary["mapping"]
    )
    comparison_df = compare_clustering_vs_classification(X_capped, y_species, scaler_df)

    plot_paths = generate_all_plots(
        X_raw=X_raw_clean,
        reps=reps,
        k_df=k_df,
        primary_info=primary,
        y_species=y_species,
        mapping=primary["mapping"],
        contingency_df=primary["contingency"],
        comparison_df=comparison_df,
        output_dir="outputs/plots",
    )

    os.makedirs("outputs", exist_ok=True)
    bounds_df = pd.DataFrame(bounds).T.reset_index().rename(columns={"index": "Feature"})
    pca_mm_var = reps["pca_variance"]["MinMaxScaler"]
    pca_std_var = reps["pca_variance"]["StandardScaler"]

    print("=== DATASET AUDIT (RAW) ===")
    print(f"Shape: {audit['shape']} | Missing: {sum(audit['missing_counts'].values())} | Duplicates removed: {dup_removed}")
    print("\n=== IQR OUTLIER BOUNDS ===")
    print(bounds_df.to_string(index=False))
    print("\n=== K-MEANS K SELECTION (MinMaxScaler, K=2..8) ===")
    print(k_df.to_string(index=False))
    print("\n=== PREPROCESSING SCALER COMPARISON (K=3) ===")
    print(scaler_df.to_string(index=False))
    print("\n=== CLUSTER PROFILES (MinMaxScaler, K=3) ===")
    print(profiles_df.to_string(index=False))
    print("\n=== NEW FLOWER CATEGORIZATION ===")
    print(new_samples_df.to_string(index=False))
    print("\n=== M5: CLUSTERING VS CLASSIFICATION ===")
    print(comparison_df.to_string(index=False))
    print(f"\nGenerated {len(plot_paths)} plots in outputs/plots/")

    summary_md = "\n".join([
        "# Results Summary — AI Assignment 2 (Iris Clustering)",
        "",
        "## 1. Raw Dataset Audit & Preprocessing (M6)",
        f"- Raw shape: `{audit['shape']}` (UCI Iris dataset exported to `iris_dataset.csv`)",
        f"- Missing values across all columns: `{sum(audit['missing_counts'].values())}` (pipeline retains `SimpleImputer(strategy='median')` safeguard)",
        f"- Exact duplicate rows removed: `{dup_removed}` (duplicate index: `{audit['duplicate_indices']}`; clean count = `{len(clean_df)}`)",
        f"- 2D PCA Explained Variance (`MinMaxScaler`): `PC1 = {pca_mm_var[0]*100:.2f}%`, `PC2 = {pca_mm_var[1]*100:.2f}%`, Total = `{pca_mm_var.sum()*100:.2f}%`",
        f"- 2D PCA Explained Variance (`StandardScaler`): `PC1 = {pca_std_var[0]*100:.2f}%`, `PC2 = {pca_std_var[1]*100:.2f}%`, Total = `{pca_std_var.sum()*100:.2f}%`",
        "",
        "### Descriptive Statistics (Raw Features)",
        audit["describe_table"].to_markdown(),
        "",
        "### IQR Outlier Bounds & Capping Summary",
        bounds_df.to_markdown(index=False),
        "",
        "### Preprocessing Representation Comparison (K-Means, K=3)",
        scaler_df.to_markdown(index=False),
        "",
        "## 2. Optimal K Selection (MinMaxScaler, K=2..8) (D3)",
        k_df.to_markdown(index=False),
        "",
        "## 3. Final K-Means Cluster Profiles & Contingency Matrix (D3)",
        f"- Selected Mapping (Hungarian Post-Hoc Alignment): `{primary['mapping']}`",
        "",
        profiles_df.to_markdown(index=False),
        "",
        "### Cluster vs. Actual Species Contingency Table",
        primary["contingency"].to_markdown(),
        "",
        "## 4. Categorization of 3 New Unseen Flowers (D3)",
        new_samples_df.to_markdown(index=False),
        "",
        "## 5. Clustering vs. Classification Comparison (M5)",
        comparison_df.to_markdown(index=False),
        "",
    ])

    with open("outputs/results_summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)
    print("Saved summary to outputs/results_summary.md")


if __name__ == "__main__":
    main()
