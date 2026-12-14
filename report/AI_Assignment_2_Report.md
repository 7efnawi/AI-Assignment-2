# Artificial Intelligence — Assignment No. 2 (Task No. 01)

| Field | Details |
| :--- | :--- |
| **Institution** | New Cairo Technological University (NCT) — Faculty of Industry and Energy Technology |
| **Unit No. & Title** | ICT - D - 414 Artificial Intelligence |
| **Qualification** | Bachelor of Technology in Information Technology (S/W Development & Network Track) — Year 4, 1st Semester |
| **Assignment No.** | Assignment No. 2 — Task No. 01 (Targeted Criteria: **P7, P8, M5, M6, D3**) |
| **Student Name** | Yousef Mahmoud Ibrahim Hefnawi |
| **Student Code / Section** | 20231397 / Section 4 |
| **Assessor / IV** | Dr. Rasha Elstohy / Prof. Assistant Eman Mounir |

---

## Scenario & Selected Dataset Overview

As an AI Analyst tasked with solving classification, regression, and clustering problems using standard datasets from the **UCI Machine Learning Repository**, **Kaggle**, and **Google Dataset Search**, the **Iris Flower Dataset** (originally introduced by R. A. Fisher, 1936; hosted on UCI ML Repository and Kaggle) was selected as the primary case study for this assignment.

**Why Iris Fits This Assignment:**

- **Clean Multi-Dimensional Structure:** Contains **150 flower specimens** described by **4 continuous morphological features** measured in centimeters (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`) and **3 botanical species** (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`, 50 samples each in raw form).
- **Ideal Benchmark for Unsupervised vs. Supervised Learning (M5 & D3):** `Iris-setosa` is linearly separable, whereas `Iris-versicolor` and `Iris-virginica` exhibit natural morphological overlap—making it an authentic testbed to demonstrate both the strengths of unsupervised clustering (`K-Means`) and the precision advantage of supervised classification (`Logistic Regression` and `KNN`).
- **Real Preprocessing Cases (M6):** Although complete with zero missing values, the raw UCI Iris dataset contains **1 exact duplicate record** (index `142`) and **4 IQR outliers** in `sepal_width`, allowing genuine data cleaning, outlier handling, and feature scaling comparisons.

---

## Task 1 — Describe Clustering: Cluster Analysis & K-Means (P7)

### 1.1 Definition and Purpose of Cluster Analysis
**Cluster Analysis** is a core **Unsupervised Learning** technique that partitions a collection of unlabeled data objects into meaningful subgroups (**clusters**) based solely on intrinsic feature similarity. Unlike supervised learning, no target labels or ground-truth categories are provided during training.

The fundamental objective of clustering is to achieve two complementary properties simultaneously:

1. **High Intra-Cluster Cohesion:** Objects placed inside the same cluster should be as similar to one another as possible (minimum within-cluster distance).
2. **High Inter-Cluster Separation:** Objects belonging to different clusters should be as distinct from one another as possible (maximum between-cluster distance).

### 1.2 Major Clustering Paradigms
Clustering algorithms differ in how they define similarity and construct groups:

| Paradigm | Core Mechanism | Representative Algorithms | Best Suited For |
| :--- | :--- | :--- | :--- |
| **Partitioning-Based** | Divides data into *K* non-overlapping subsets by optimizing a distance objective around centers. | **K-Means**, K-Medoids (PAM) | Compact, roughly spherical clusters of similar size; fast on large tabular datasets. |
| **Hierarchical** | Builds a nested tree (**dendrogram**) either bottom-up (agglomerative) or top-down (divisive). | Agglomerative Clustering, BIRCH | Exploring multi-level taxonomy without committing to *K* upfront; smaller datasets. |
| **Density-Based** | Groups densely packed regions separated by sparse areas; marks isolated points as noise. | **DBSCAN**, HDBSCAN, OPTICS | Arbitrary (non-spherical) cluster shapes and noisy datasets with outliers. |

### 1.3 K-Means Clustering Algorithm
**K-Means** (MacQueen, 1967; Lloyd's iterative refinement) is the most widely used partitioning clustering algorithm. It partitions *N* observations {**x**<sub>1</sub>, **x**<sub>2</sub>, …, **x**<sub>N</sub>} ⊂ ℝ<sup>d</sup> into *K* disjoint clusters {*C*<sub>1</sub>, *C*<sub>2</sub>, …, *C*<sub>K</sub>}, where each cluster *C*<sub>k</sub> is represented by its **centroid** **μ**<sub>k</sub> (the arithmetic mean vector of all points assigned to *C*<sub>k</sub>).

K-Means minimizes the **Within-Cluster Sum of Squares (WCSS)**, also known as **Inertia**:

> **WCSS Objective:**  
> *J* = ∑<sub>k=1..K</sub> ∑<sub>x<sub>i</sub> ∈ C<sub>k</sub></sub> ‖ **x**<sub>i</sub> − **μ**<sub>k</sub> ‖<sub>2</sub><sup>2</sup>

where ‖**x**<sub>i</sub> − **μ**<sub>k</sub>‖<sub>2</sub> is the Euclidean distance between object **x**<sub>i</sub> and centroid **μ**<sub>k</sub>.

**Strengths of K-Means:**

- **Computational Efficiency:** Linear time complexity *O*(*N* · *K* · *d* · *t*) per run (*t* iterations), making it fast and scalable.
- **Interpretability:** Each cluster is summarized cleanly by a single centroid vector representing the "typical" member of that group.
- **Guaranteed Convergence:** Each assignment/update step monotonically reduces WCSS until reaching a local minimum.

**Limitations of K-Means:**

- **Requires Pre-Specifying *K*:** The analyst must choose the number of clusters *K* before fitting (addressed via Elbow and Silhouette methods).
- **Sensitivity to Initialization:** Random initial centroids can trap K-Means in poor local optima (addressed via **K-Means++** seeding and multiple restarts `n_init`).
- **Scale & Outlier Sensitivity:** Because Euclidean distance depends directly on raw feature magnitudes and squared deviations, unscaled features or extreme outliers distort centroids—making **preprocessing (M6)** essential.
- **Geometric Assumption:** Assumes roughly convex, spherical, evenly sized clusters.

---

## Task 2 — Illustrate How K-Means Can Be Applied for Solving a Clustering Problem (P8)

### 2.1 Step-by-Step Applied K-Means Workflow
To solve a real-world clustering problem—such as grouping unlabeled Iris flowers into natural botanical categories—K-Means is executed in six structured stages, illustrated in Figure 1:

1. **Load and Preprocess Features:** Remove any non-feature identifiers or ground-truth labels (`species`), remove exact duplicate records, handle missing values and outliers, and scale features (`MinMaxScaler` to [0, 1]) so every measurement contributes fairly to Euclidean distance.
2. **Select the Optimal Number of Clusters (*K*):** Because labels are absent during training, evaluate candidate values *K* ∈ {2, 3, …, 8} using the **Elbow Method (WCSS)** and **Silhouette Coefficient** to identify the natural grouping count (*K* = 3).
3. **Initialize *K* Centroids (K-Means++):** Place *K* = 3 initial centroids **μ**<sub>1</sub>, **μ**<sub>2</sub>, **μ**<sub>3</sub> using **K-Means++** probabilistic seeding, which spreads initial centers far apart to avoid poor local minima.
4. **Assignment Step (Expectation):** Compute the Euclidean distance from every flower **x**<sub>i</sub> to all *K* centroids and assign **x**<sub>i</sub> to the closest cluster:  
   *c*<sup>(i)</sup> = argmin<sub>k ∈ {1..K}</sub> ‖ **x**<sub>i</sub> − **μ**<sub>k</sub> ‖<sub>2</sub><sup>2</sup>
5. **Update Step (Maximization):** Recompute each centroid **μ**<sub>k</sub> as the mean feature vector of all flowers currently assigned to cluster *C*<sub>k</sub>:  
   **μ**<sub>k</sub> = (1 / |*C*<sub>k</sub>|) · ∑<sub>x<sub>i</sub> ∈ C<sub>k</sub></sub> **x**<sub>i</sub>
6. **Convergence & Categorization:** Repeat Steps 4 and 5 until cluster assignments stop changing (or centroid shift falls below tolerance). Finally, interpret each centroid profile and assign new unseen specimens to their nearest centroid.

![K-Means Clustering Workflow Applied to the Iris Dataset](../outputs/plots/01_kmeans_workflow.png)
*Figure 1: End-to-end six-stage K-Means workflow showing the iterative Assignment–Update convergence loop applied to the Iris dataset.*

### 2.2 Worked Numerical Example (Single Assignment Step)
To illustrate the mechanics concretely, consider a scaled unseen flower specimen (Specimen A from our experiment) represented in `[0, 1]` MinMax-scaled space (`[sepal_length, sepal_width, petal_length, petal_width]`):

- **Scaled Specimen A:** **x** = `[0.1944, 0.6750, 0.0847, 0.0417]`
- **Converged Cluster 1 Centroid (Setosa profile):** **μ**<sub>1</sub> = `[0.1961, 0.6840, 0.0786, 0.0608]`
- **Converged Cluster 0 Centroid (Versicolor profile):** **μ**<sub>0</sub> = `[0.4363, 0.3358, 0.5718, 0.5460]`
- **Converged Cluster 2 Centroid (Virginica profile):** **μ**<sub>2</sub> = `[0.7037, 0.5207, 0.7875, 0.8130]`

Computing the Euclidean distance to Cluster 1:

> *d*(**x**, **μ**<sub>1</sub>) = √[ (0.1944 − 0.1961)<sup>2</sup> + (0.6750 − 0.6840)<sup>2</sup> + (0.0847 − 0.0786)<sup>2</sup> + (0.0417 − 0.0608)<sup>2</sup> ] ≈ **0.0220**

Because *d*(**x**, **μ**<sub>1</sub>) = `0.0220` is far smaller than the distances to Cluster 0 (*d* ≈ `0.785`) and Cluster 2 (*d* ≈ `1.174`), K-Means immediately categorizes Specimen A into **Cluster 1**.

<div style="page-break-before: always;"></div>

## Task 3 — Compare Between Clustering and Classification in the Selected Case (M5)

### 3.1 Conceptual Comparison (Iris Case Study)
Although both **Clustering** and **Classification** place Iris flowers into categories, they solve fundamentally different machine learning problems:

| Comparison Dimension | Clustering (e.g., K-Means on Iris) | Classification (e.g., Logistic Regression / KNN on Iris) |
| :--- | :--- | :--- |
| **Learning Paradigm** | **Unsupervised Learning** | **Supervised Learning** |
| **Use of Target Labels (`species`)** | **No labels used** during training; groups are inferred from feature geometry alone. | **Requires labeled training data** (*X*, *y*) mapping measurements to `setosa`, `versicolor`, `virginica`. |
| **Core Objective** | Discover hidden structure and group similar flowers by minimizing intra-cluster variance (WCSS). | Learn explicit decision boundaries that minimize classification error on known species labels. |
| **Output** | Arbitrary cluster IDs (`0, 1, 2`) requiring domain profiling to interpret. | Direct semantic class predictions (`Iris-setosa`, etc.) and class probabilities. |
| **Evaluation Metrics** | Internal: Silhouette Score, Davies-Bouldin, Inertia. External (if ground truth exists for audit): ARI, NMI, Purity. | Stratified Cross-Validation Accuracy, Test Accuracy, Precision, Recall, Macro F1-Score. |
| **Typical Algorithms** | K-Means, Hierarchical Clustering, DBSCAN, GMM | Logistic Regression, KNN, Decision Trees, SVM, Random Forest |
| **Strength in Iris Case** | Separates `Iris-setosa` with **100% purity** without ever seeing a single botanical label. | Resolves the tight `versicolor`–`virginica` overlap accurately using labeled boundaries. |
| **Limitation in Iris Case** | Confuses overlapping boundary points between `versicolor` and `virginica` (`18/149` misalignments). | Cannot work if species labels are missing, costly to collect, or incomplete. |

### 3.2 Empirical Comparison on the Same Preprocessed Iris Dataset (*N* = 149)
To provide an objective, apples-to-apples comparison on the identical cleaned Iris dataset (`149` unique records after duplicate removal and IQR capping), we evaluated two **Unsupervised K-Means** configurations alongside two **Supervised Classifiers** (`Logistic Regression` and `KNN, k=5`) using 5-Fold Stratified Cross-Validation and an 80/20 stratified train–test split (`random_state=42`):

| Model | Paradigm | Uses Labels | 5-Fold CV Accuracy | Test / Aligned Accuracy | Macro F1-Score | ARI | Silhouette |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **K-Means (MinMaxScaler)** | Unsupervised Clustering | No | — | **0.8792** | **0.8778** | **0.7019** | **0.4909** |
| **K-Means (StandardScaler)** | Unsupervised Clustering | No | — | 0.8389 | 0.8382 | 0.6303 | 0.4627 |
| **Logistic Regression** | Supervised Classification | Yes | **0.9662** | **0.9333** | **0.9333** | 0.8067 | — |
| **KNN Classifier (*k* = 5)** | Supervised Classification | Yes | **0.9531** | **0.9333** | **0.9327** | **0.8082** | — |

![Clustering vs Classification Performance on Iris](../outputs/plots/06_clustering_vs_classification.png)
*Figure 2: Quantitative comparison of Unsupervised K-Means clustering against Supervised Classification baselines on the preprocessed Iris dataset.*

### 3.3 Analytical Conclusion
As Figure 2 confirms, supervised classifiers outperform unsupervised K-Means in predictive accuracy (**96.62% CV / 93.33% Test** for Logistic Regression vs. **87.92%** post-hoc aligned accuracy for K-Means with `MinMaxScaler`). This gap arises because supervised models directly exploit species labels to draw a tilted hyperplane or local neighborhood boundary separating `Iris-versicolor` from `Iris-virginica`. Conversely, K-Means has **zero label supervision** yet still recovers **70.19% Adjusted Rand Index (ARI)** and **100% Setosa purity**—proving that clustering is the right tool for exploratory discovery and unlabeled segmentation, while classification is the right tool when labeled ground truth is available and high decision accuracy is required.

---

## Task 4 — Prepare the Dataset Using Different Pre-Processing Techniques (M6)

### 4.1 Raw Dataset Audit
Before modifying any values, `audit_dataset()` in `preprocessing.py` inspected `iris_dataset.csv`:

| Feature | Count | Mean | Std | Min | 25% | Median (50%) | 75% | Max | IQR Outliers |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sepal_length` | 150 | 5.843 | 0.828 | 4.30 | 5.10 | 5.80 | 6.40 | 7.90 | 0 |
| `sepal_width` | 150 | 3.057 | 0.436 | 2.00 | 2.80 | 3.00 | 3.30 | 4.40 | **4** |
| `petal_length` | 150 | 3.758 | 1.765 | 1.00 | 1.60 | 4.35 | 5.10 | 6.90 | 0 |
| `petal_width` | 150 | 1.199 | 0.762 | 0.10 | 0.30 | 1.30 | 1.80 | 2.50 | 0 |

- **Missing Values:** `0` across all 5 columns.
- **Exact Duplicates:** `1` exact duplicate row detected at index `142` (identical to row `101`: `[5.8, 2.7, 5.1, 1.9, Iris-virginica]`).

### 4.2 Applied Pre-Processing Pipeline (5 Techniques)
To prepare the dataset cleanly for distance-based clustering without target leakage, five preprocessing techniques were implemented in `preprocessing.py`:

1. **Feature Selection / Target Removal:** Dropped the `species` column prior to clustering so the K-Means algorithm remains strictly unsupervised; `species` was retained separately solely for post-hoc validation.
2. **Exact Duplicate Removal:** Removed the 1 duplicate record (`150 → 149` unique flowers) so repeated observations do not artificially pull a centroid toward duplicated coordinates.
3. **Missing Value Imputation Safeguard (`SimpleImputer`):** Wrapped all feature pipelines with `SimpleImputer(strategy="median")` as a production safeguard so future unseen specimens with missing measurements are handled deterministically without breaking K-Means.
4. **Outlier Detection & IQR Winsorization (Capping):** Applied Tukey's Interquartile Range rule ([Q<sub>1</sub> − 1.5 × IQR, Q<sub>3</sub> + 1.5 × IQR]) to clip extreme values without discarding valid specimens:
    - `sepal_width` bounds: **`[2.05, 4.05]` cm** → **4 outliers capped** (values at `2.0`, `4.1`, `4.2`, and `4.4` cm).
    - `sepal_length`, `petal_length`, and `petal_width` had **0 outliers** outside their IQR fences (`[3.15, 8.35]`, `[-3.65, 10.35]`, and `[-1.95, 4.05]`).
5. **Feature Scaling Comparison (`StandardScaler` vs. `MinMaxScaler`) & 2D PCA:** Evaluated `Unscaled`, `StandardScaler` (*z* = (*x* − μ) / σ), and `MinMaxScaler` (*x*' = (*x* − *x*<sub>min</sub>) / (*x*<sub>max</sub> − *x*<sub>min</sub>) ∈ `[0, 1]`) on K-Means (*K* = 3), alongside 2D Principal Component Analysis (`PCA`) for visualization.

![Preprocessing Feature Distributions Comparison](../outputs/plots/02_preprocessing_distributions.png)
*Figure 3: Feature distributions across Raw cm values (showing `sepal_width` outliers), StandardScaler (Z-score), and MinMaxScaler (`[0, 1]`).*

### 4.3 Quantitative Impact of Feature Scaling on K-Means (*K* = 3)

| Preprocessing Representation | Inertia (WCSS) | Silhouette Score | Davies-Bouldin (Lower = Better) | ARI | NMI | Mapped Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Unscaled (Raw cm)** | 77.200 | 0.5567 | 0.6574 | 0.7435 | 0.7654 | 0.8993 | 0.8975 |
| **StandardScaler (Z-score)** | 137.343 | 0.4627 | 0.8317 | 0.6303 | 0.6654 | 0.8389 | 0.8382 |
| **MinMaxScaler (`[0, 1]`) — Selected** | **7.848** | **0.4909** | **0.7889** | **0.7019** | **0.7218** | **0.8792** | **0.8778** |

**Engineering Insight (Why `MinMaxScaler` Was Selected):**
In raw units, `petal_length` spans `5.9` cm while `petal_width` spans only `2.4` cm, giving `petal_length` disproportionate weight in Euclidean distance. Standardizing with `StandardScaler` forces every feature to unit variance (σ = 1), which inadvertently amplifies the variance of `sepal_width` (the noisiest, least species-discriminative feature) and drops ARI from `0.7019` to `0.6303`. **`MinMaxScaler`** resolves scale imbalance by placing all four features cleanly onto `[0, 1]` while preserving the compact relative spread of the petal features—delivering higher Silhouette (`0.4909` vs. `0.4627`), lower Davies-Bouldin (`0.7889` vs. `0.8317`), and +4.03% higher species alignment (`87.92%` vs. `83.89%`) than `StandardScaler`. Furthermore, 2D PCA on the `MinMaxScaler` matrix captures **95.96%** of total variance (`PC1 = 81.30%`, `PC2 = 14.66%`), enabling faithful two-dimensional visualization.

---

## Task 5 — Develop a K-Means Cluster Model to Categorize Dataset Objects (D3)

### 5.1 Model Configuration & Optimal *K* Validation
We trained `KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)` on the preprocessed `MinMaxScaler` matrix (*N* = 149). To validate *K* = 3 objectively without using labels, internal cluster quality metrics were computed across *K* = 2 … 8:

| *K* | Inertia (WCSS) | Silhouette Score | Davies-Bouldin | Calinski-Harabasz | Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | 13.238 | 0.6206 | 0.5101 | 328.51 | Merges `versicolor` + `virginica` into one large cluster (under-segmented). |
| **3** | **7.848** | **0.4909** | **0.7889** | **325.34** | **Sharp Elbow bend (40.7% WCSS drop from *K* = 2) + strong Silhouette & CH index.** |
| 4 | 6.266 | 0.4363 | 0.9177 | 282.01 | Diminishing WCSS gain; splits natural groups unnecessarily. |
| 5 | 5.099 | 0.3570 | 0.9456 | 266.36 | Fragmented clusters; Silhouette drops noticeably. |
| 6 | 4.444 | 0.3484 | 0.9953 | 246.97 | Over-segmented. |
| 7 | 3.945 | 0.3458 | 1.0572 | 233.25 | Over-segmented. |
| 8 | 3.515 | 0.3344 | 1.0237 | 225.26 | Over-segmented. |

![Elbow Method and Silhouette Score Across K=2..8](../outputs/plots/03_elbow_and_silhouette.png)
*Figure 4: Elbow curve (WCSS drop) and Silhouette Coefficient across *K* = 2 … 8, confirming *K* = 3 as the optimal balance.*

### 5.2 Cluster Visualization & Post-Hoc Contingency Validation
Projecting the four scaled features onto 2D PCA (`95.96%` variance retained) shows how closely the unsupervised K-Means partitions mirror the real botanical structure (Figure 5), and Figure 6 quantifies the exact sample-by-sample alignment across all 149 unique flowers:

![Unsupervised K-Means Clusters vs Actual Iris Species on 2D PCA](../outputs/plots/04_kmeans_clusters_pca.png)
*Figure 5: Left — Unsupervised K-Means (*K* = 3) cluster assignments and centroids (gold stars) in 2D PCA space. Right — Actual Iris species shown strictly for post-hoc validation.*

![K-Means Cluster vs Actual Species Contingency Matrix](../outputs/plots/05_cluster_vs_species_heatmap.png)
*Figure 6: Contingency matrix comparing assigned K-Means clusters against actual Iris species (*N* = 149).*

### 5.3 Cluster Profiles (Original Centimeter Scale)
Mapping each cluster ID back to its original centimeter measurements reveals three distinct morphological profiles:

| Cluster ID | Mapped Species | Size (*N*) | Sepal Length Mean | Sepal Width Mean | Petal Length Mean | Petal Width Mean | Dominant Species | Purity (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cluster 1** | `Iris-setosa` | 50 | 5.01 cm | 3.42 cm | 1.46 cm | 0.25 cm | `Iris-setosa` | **100.0%** |
| **Cluster 0** | `Iris-versicolor` | 58 | 5.87 cm | 2.72 cm | 4.37 cm | 1.41 cm | `Iris-versicolor` | **77.6%** |
| **Cluster 2** | `Iris-virginica` | 41 | 6.83 cm | 3.09 cm | 5.65 cm | 2.05 cm | `Iris-virginica` | **87.8%** |

- **Cluster 1 (`Iris-setosa`):** Compact, wide-sepal, tiny-petal flowers (`1.46 cm` petal length, `0.25 cm` petal width) separated with **50/50 (100%) purity**.
- **Cluster 0 (`Iris-versicolor`):** Medium-sized flowers (`4.37 cm` petal length, `1.41 cm` petal width), capturing `45/50` Versicolor specimens alongside `13` smaller-petal Virginica boundary specimens (`77.6%` purity).
- **Cluster 2 (`Iris-virginica`):** Large-petal, long-sepal flowers (`5.65 cm` petal length, `2.05 cm` petal width), capturing `36/49` unique Virginica specimens and `5` larger Versicolor specimens (`87.8%` purity).

### 5.4 Categorizing New Unseen Flower Objects
Using the fitted `MinMaxScaler` pipeline and K-Means centroids, three unseen flower specimens were categorized automatically:

| Unseen Specimen | Sepal L | Sepal W | Petal L | Petal W | Assigned Cluster | Mapped Species | Distance to Centroid |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Specimen A (Short/Narrow Petal)** | 5.0 | 3.4 | 1.5 | 0.2 | **Cluster 1** | `Iris-setosa` | `0.0220` |
| **Specimen B (Medium Petal)** | 5.9 | 2.8 | 4.3 | 1.3 | **Cluster 0** | `Iris-versicolor` | `0.0602` |
| **Specimen C (Long/Wide Petal)** | 6.7 | 3.1 | 5.6 | 2.2 | **Cluster 2** | `Iris-virginica` | `0.0716` |

### 5.5 Technical Verdict & Practical Recommendations
The developed K-Means model (`K=3`, `k-means++`, `MinMaxScaler` after duplicate removal and IQR capping) achieves a **Silhouette Score of 0.4909**, **ARI of 0.7019**, **NMI of 0.7218**, and **87.92% post-hoc alignment accuracy** across 149 unique Iris specimens without using any target labels during training. For future production scenarios where `versicolor` and `virginica` overlap more densely or form elliptical sub-clusters, **Gaussian Mixture Models (GMM)** or **Supervised Classification (Logistic Regression / KNN)**—if labels can be acquired—can further raise boundary accuracy above **93–96%**.
