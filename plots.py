"""Matplotlib visualization generators for AI Assignment 2 (P8, M5, M6, D3)."""

import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from preprocessing import FEATURE_COLS

SHORT_FEATURES = ["Sepal\nLength", "Sepal\nWidth", "Petal\nLength", "Petal\nWidth"]
CLUSTER_COLORS = ["#1f77b4", "#2ca02c", "#d95f02"]
SPECIES_ORDER = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
SPECIES_COLORS = {
    "Iris-setosa": "#1f77b4",
    "Iris-versicolor": "#2ca02c",
    "Iris-virginica": "#d95f02",
}


def _plot_kmeans_workflow(path: str) -> None:
    """P8: Two-row clean architectural workflow diagram for applying K-Means."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        5.5,
        4.85,
        "K-Means Clustering Workflow Applied to the Iris Dataset",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#12355b",
    )

    boxes = [
        (0.5, 2.85, 2.75, 1.35, "1. Load & Preprocess", "Drop target label, deduplicate,\ncap IQR outliers, MinMaxScale", "#e8f1f8", "#1f5a8a"),
        (4.125, 2.85, 2.75, 1.35, "2. Select K (K=3)", "Evaluate Elbow (WCSS) &\nSilhouette across K = 2..8", "#e8f1f8", "#1f5a8a"),
        (7.75, 2.85, 2.75, 1.35, "3. Initialize Centroids", "Place K=3 initial centroids\nusing K-Means++ seeding", "#e7f6f2", "#147a6c"),
        (7.75, 0.75, 2.75, 1.35, "4. Assign Objects", "Compute Euclidean distance;\nassign each flower to nearest c_k", "#fff6e5", "#b87400"),
        (4.125, 0.75, 2.75, 1.35, "5. Update Centroids", "Recompute each centroid c_k\nas mean of assigned flowers", "#fff6e5", "#b87400"),
        (0.5, 0.75, 2.75, 1.35, "6. Converge & Categorize", "Stop when assignments stabilize;\nprofile & classify new flowers", "#eaf6ea", "#2a7b2e"),
    ]

    for x, y, w, h, title, desc, fc, ec in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=10, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h * 0.30, desc, ha="center", va="center", fontsize=8.3, color="#222222")

    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.8, color="#334e68")
    # 1 -> 2 -> 3
    ax.add_patch(FancyArrowPatch((3.33, 3.52), (4.04, 3.52), **arrow_kw))
    ax.add_patch(FancyArrowPatch((6.96, 3.52), (7.67, 3.52), **arrow_kw))
    # 3 -> 4 (down)
    ax.add_patch(FancyArrowPatch((9.125, 2.77), (9.125, 2.18), **arrow_kw))
    # 4 -> 5 (left)
    ax.add_patch(FancyArrowPatch((7.67, 1.42), (6.96, 1.42), **arrow_kw))
    # 5 -> 6 (left, converged)
    ax.add_patch(FancyArrowPatch((4.04, 1.42), (3.33, 1.42), **arrow_kw))
    ax.text(
        3.685,
        1.64,
        "Converged",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#2a7b2e",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#eaf6ea", edgecolor="#2a7b2e", linewidth=0.8),
    )

    # Iterative loop arrow from 5 back to 4
    loop_arrow = FancyArrowPatch(
        (5.5, 0.68),
        (9.125, 0.68),
        connectionstyle="arc3,rad=0.22",
        arrowstyle="-|>,head_length=0.55,head_width=0.35",
        lw=1.6,
        linestyle="--",
        color="#b87400",
    )
    ax.add_patch(loop_arrow)
    ax.text(7.28, 0.14, "Repeat Steps 4 & 5 until centroids stop moving", ha="center", va="center", fontsize=8.5, color="#b87400", fontweight="bold")

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def _plot_preprocessing_distributions(X_raw, reps, path: str) -> None:
    """M6: Side-by-side boxplots comparing Raw, StandardScaler, and MinMaxScaler."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))

    panels = [
        ("Raw Features (cm)\n(Note Sepal Width Outliers)", X_raw.values, "Value (cm)"),
        ("IQR Capped + StandardScaler\n(Mean = 0, Std = 1)", reps["arrays"]["StandardScaler"], "Z-Score"),
        ("IQR Capped + MinMaxScaler\n(Bounded [0, 1] — Selected)", reps["arrays"]["MinMaxScaler"], "Scaled Value [0, 1]"),
    ]

    for ax, (title, data, ylabel) in zip(axes, panels):
        bp = ax.boxplot(data, tick_labels=SHORT_FEATURES, patch_artist=True, widths=0.55)
        for patch, color in zip(bp["boxes"], ["#4c72b0", "#55a868", "#dd8452", "#8172b3"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for median in bp["medians"]:
            median.set_color("#111111")
            median.set_linewidth(1.6)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.tick_params(axis="x", labelsize=8.5)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def _plot_elbow_and_silhouette(k_df, path: str) -> None:
    """D3: Elbow (WCSS) and Silhouette Score curves across K = 2..8."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ks = k_df["K"].values
    inertias = k_df["Inertia"].values
    sils = k_df["Silhouette"].values

    ax1.plot(ks, inertias, marker="o", linewidth=2.2, color="#1f5a8a")
    ax1.axvline(3, color="#c44e52", linestyle="--", linewidth=1.6, label="Selected K = 3 (Elbow)")
    k3_inertia = float(k_df.loc[k_df["K"] == 3, "Inertia"].iloc[0])
    ax1.scatter([3], [k3_inertia], color="#c44e52", s=95, zorder=5)
    ax1.annotate(
        f"K=3\nWCSS={k3_inertia:.2f}",
        xy=(3, k3_inertia),
        xytext=(3.55, k3_inertia + (inertias.max() - inertias.min()) * 0.14),
        arrowprops=dict(arrowstyle="->", color="#c44e52"),
        fontsize=9,
        fontweight="bold",
        color="#c44e52",
    )
    ax1.set_title("Elbow Method (WCSS / Inertia vs K)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax1.set_xticks(ks)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right")

    ax2.plot(ks, sils, marker="s", linewidth=2.2, color="#147a6c")
    ax2.axvline(3, color="#c44e52", linestyle="--", linewidth=1.6, label="Selected K = 3")
    k3_sil = float(k_df.loc[k_df["K"] == 3, "Silhouette"].iloc[0])
    ax2.scatter([3], [k3_sil], color="#c44e52", s=95, zorder=5)
    ax2.annotate(
        f"K=3\nSil={k3_sil:.3f}",
        xy=(3, k3_sil),
        xytext=(3.55, k3_sil + 0.03),
        arrowprops=dict(arrowstyle="->", color="#c44e52"),
        fontsize=9,
        fontweight="bold",
        color="#c44e52",
    )
    ax2.set_title("Silhouette Score vs Number of Clusters (K)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Mean Silhouette Coefficient")
    ax2.set_xticks(ks)
    ax2.set_ylim(max(0.25, sils.min() - 0.08), min(0.85, sils.max() + 0.12))
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def _plot_kmeans_clusters_pca(reps, primary_info, y_species, mapping, path: str) -> None:
    """D3: 2D PCA projection showing K-Means clusters + centroids vs actual Iris species."""
    X_pca = reps["pca_arrays"]["MinMaxScaler"]
    var_ratio = reps["pca_variance"]["MinMaxScaler"]
    pca_model = reps["pca_models"]["MinMaxScaler"]
    centroids_pca = pca_model.transform(primary_info["model"].cluster_centers_)
    labels = primary_info["labels"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), sharex=True, sharey=True)

    # Left: Unsupervised K-Means Clusters
    for cid in sorted(mapping.keys()):
        mask = labels == cid
        species_tag = mapping[cid]
        ax1.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=52,
            alpha=0.82,
            color=CLUSTER_COLORS[cid % len(CLUSTER_COLORS)],
            label=f"Cluster {cid} ({species_tag})",
            edgecolor="white",
            linewidth=0.5,
        )
    ax1.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        s=250,
        marker="*",
        color="gold",
        edgecolor="black",
        linewidth=1.1,
        zorder=6,
        label="Cluster Centroids",
    )
    ax1.set_title("Unsupervised K-Means (K=3) on 2D PCA", fontsize=11, fontweight="bold")
    ax1.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}% variance)")
    ax1.set_ylabel(f"PC2 ({var_ratio[1] * 100:.1f}% variance)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="best", fontsize=8.5)

    # Right: Ground Truth Species (Post-hoc Reference Only)
    y_arr = np.asarray(y_species)
    for sp in SPECIES_ORDER:
        mask = y_arr == sp
        ax2.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=52,
            alpha=0.82,
            color=SPECIES_COLORS[sp],
            label=sp,
            edgecolor="white",
            linewidth=0.5,
        )
    ax2.set_title("Actual Iris Species (Post-Hoc Validation)", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}% variance)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def _plot_cluster_species_heatmap(contingency_df, mapping, path: str) -> None:
    """D3/M5: Annotated heatmap of K-Means cluster assignments vs actual species."""
    ordered_cids = sorted(mapping.keys(), key=lambda c: SPECIES_ORDER.index(mapping[c]))
    matrix = contingency_df.loc[ordered_cids, SPECIES_ORDER].values
    row_labels = [f"Cluster {cid}\n({mapping[cid]})" for cid in ordered_cids]

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sample Count", fontsize=9.5)

    ax.set_xticks(np.arange(len(SPECIES_ORDER)))
    ax.set_xticklabels(SPECIES_ORDER, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Actual Iris Species (Ground Truth)", fontsize=10.5, labelpad=8)
    ax.set_ylabel("K-Means Assigned Cluster", fontsize=10.5, labelpad=8)
    ax.set_title("K-Means Cluster vs. Actual Species Contingency Matrix (N=149)", fontsize=11.2, fontweight="bold", pad=12)

    thresh = matrix.max() / 2.0
    total = matrix.sum()
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            pct = (val / total) * 100.0
            color = "white" if val > thresh else "#111111"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def _plot_clustering_vs_classification(comparison_df, path: str) -> None:
    """M5: Grouped bar chart comparing Clustering vs Classification performance."""
    models = comparison_df["Model"].tolist()
    primary_acc = comparison_df["Test_or_Aligned_Accuracy"].astype(float).tolist()
    f1_scores = comparison_df["F1_Macro"].astype(float).tolist()

    x = np.arange(len(models))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    bars1 = ax.bar(x - width / 2, primary_acc, width, label="Test / Mapped Accuracy", color="#1f5a8a")
    bars2 = ax.bar(x + width / 2, f1_scores, width, label="Macro F1-Score", color="#147a6c")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.015,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.axvline(1.5, color="#888888", linestyle="--", linewidth=1.2)
    ax.text(0.5, 1.07, "Unsupervised (No Labels)", ha="center", fontsize=9.5, fontweight="bold", color="#b87400")
    ax.text(2.5, 1.07, "Supervised (Uses Labels)", ha="center", fontsize=9.5, fontweight="bold", color="#2a7b2e")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("Clustering (Unsupervised) vs. Classification (Supervised) on Iris", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=True)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def generate_all_plots(
    X_raw,
    reps,
    k_df,
    primary_info,
    y_species,
    mapping,
    contingency_df,
    comparison_df,
    output_dir="outputs/plots",
) -> list[str]:
    """Generate all 6 report figures and return their saved file paths."""
    os.makedirs(output_dir, exist_ok=True)
    paths = [
        os.path.join(output_dir, "01_kmeans_workflow.png"),
        os.path.join(output_dir, "02_preprocessing_distributions.png"),
        os.path.join(output_dir, "03_elbow_and_silhouette.png"),
        os.path.join(output_dir, "04_kmeans_clusters_pca.png"),
        os.path.join(output_dir, "05_cluster_vs_species_heatmap.png"),
        os.path.join(output_dir, "06_clustering_vs_classification.png"),
    ]

    _plot_kmeans_workflow(paths[0])
    _plot_preprocessing_distributions(X_raw, reps, paths[1])
    _plot_elbow_and_silhouette(k_df, paths[2])
    _plot_kmeans_clusters_pca(reps, primary_info, y_species, mapping, paths[3])
    _plot_cluster_species_heatmap(contingency_df, mapping, paths[4])
    _plot_clustering_vs_classification(comparison_df, paths[5])
    return paths
