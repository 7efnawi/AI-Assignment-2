# Results Summary — AI Assignment 2 (Iris Clustering)

## 1. Raw Dataset Audit & Preprocessing (M6)
- Raw shape: `(150, 5)` (UCI Iris dataset exported to `iris_dataset.csv`)
- Missing values across all columns: `0` (pipeline retains `SimpleImputer(strategy='median')` safeguard)
- Exact duplicate rows removed: `1` (duplicate index: `[142]`; clean count = `149`)
- 2D PCA Explained Variance (`MinMaxScaler`): `PC1 = 81.30%`, `PC2 = 14.66%`, Total = `95.96%`
- 2D PCA Explained Variance (`StandardScaler`): `PC1 = 72.99%`, `PC2 = 22.84%`, Total = `95.83%`

### Descriptive Statistics (Raw Features)
|       |   sepal_length |   sepal_width |   petal_length |   petal_width |
|:------|---------------:|--------------:|---------------:|--------------:|
| count |        150     |       150     |        150     |       150     |
| mean  |          5.843 |         3.057 |          3.758 |         1.199 |
| std   |          0.828 |         0.436 |          1.765 |         0.762 |
| min   |          4.3   |         2     |          1     |         0.1   |
| 25%   |          5.1   |         2.8   |          1.6   |         0.3   |
| 50%   |          5.8   |         3     |          4.35  |         1.3   |
| 75%   |          6.4   |         3.3   |          5.1   |         1.8   |
| max   |          7.9   |         4.4   |          6.9   |         2.5   |

### IQR Outlier Bounds & Capping Summary
| Feature      |   lower |   upper |   capped_count |
|:-------------|--------:|--------:|---------------:|
| sepal_length |    3.15 |    8.35 |              0 |
| sepal_width  |    2.05 |    4.05 |              4 |
| petal_length |   -3.65 |   10.35 |              0 |
| petal_width  |   -1.95 |    4.05 |              0 |

### Preprocessing Representation Comparison (K-Means, K=3)
| Representation   |   Inertia |   Silhouette |   Davies_Bouldin |    ARI |    NMI |   Mapped_Accuracy |   Macro_F1 |
|:-----------------|----------:|-------------:|-----------------:|-------:|-------:|------------------:|-----------:|
| Unscaled         |    77.2   |       0.5567 |           0.6574 | 0.7435 | 0.7654 |            0.8993 |     0.8975 |
| StandardScaler   |   137.343 |       0.4627 |           0.8317 | 0.6303 | 0.6654 |            0.8389 |     0.8382 |
| MinMaxScaler     |     7.848 |       0.4909 |           0.7889 | 0.7019 | 0.7218 |            0.8792 |     0.8778 |

## 2. Optimal K Selection (MinMaxScaler, K=2..8) (D3)
|   K |   Inertia |   Silhouette |   Davies_Bouldin |   Calinski_Harabasz |
|----:|----------:|-------------:|-----------------:|--------------------:|
|   2 |    13.238 |       0.6206 |           0.5101 |              328.51 |
|   3 |     7.848 |       0.4909 |           0.7889 |              325.34 |
|   4 |     6.266 |       0.4363 |           0.9177 |              282.01 |
|   5 |     5.099 |       0.357  |           0.9456 |              266.36 |
|   6 |     4.444 |       0.3484 |           0.9953 |              246.97 |
|   7 |     3.945 |       0.3458 |           1.0572 |              233.25 |
|   8 |     3.515 |       0.3344 |           1.0237 |              225.26 |

## 3. Final K-Means Cluster Profiles & Contingency Matrix (D3)
- Selected Mapping (Hungarian Post-Hoc Alignment): `{0: 'Iris-versicolor', 1: 'Iris-setosa', 2: 'Iris-virginica'}`

|   Cluster | Assigned_Label   |   Size |   Sepal_Length_Mean |   Sepal_Width_Mean |   Petal_Length_Mean |   Petal_Width_Mean | Dominant_Species   |   Purity_% |
|----------:|:-----------------|-------:|--------------------:|-------------------:|--------------------:|-------------------:|:-------------------|-----------:|
|         0 | Iris-versicolor  |     58 |                5.87 |               2.72 |                4.37 |               1.41 | Iris-versicolor    |       77.6 |
|         1 | Iris-setosa      |     50 |                5.01 |               3.42 |                1.46 |               0.25 | Iris-setosa        |      100   |
|         2 | Iris-virginica   |     41 |                6.83 |               3.09 |                5.65 |               2.05 | Iris-virginica     |       87.8 |

### Cluster vs. Actual Species Contingency Table
|   Cluster |   Iris-setosa |   Iris-versicolor |   Iris-virginica |
|----------:|--------------:|------------------:|-----------------:|
|         0 |             0 |                45 |               13 |
|         1 |            50 |                 0 |                0 |
|         2 |             0 |                 5 |               36 |

## 4. Categorization of 3 New Unseen Flowers (D3)
| Sample                          |   sepal_length |   sepal_width |   petal_length |   petal_width |   Cluster_ID | Mapped_Species   |   Dist_to_Assigned_Centroid |
|:--------------------------------|---------------:|--------------:|---------------:|--------------:|-------------:|:-----------------|----------------------------:|
| Specimen A (Short/Narrow Petal) |            5   |           3.4 |            1.5 |           0.2 |            1 | Iris-setosa      |                      0.022  |
| Specimen B (Medium Petal)       |            5.9 |           2.8 |            4.3 |           1.3 |            0 | Iris-versicolor  |                      0.0602 |
| Specimen C (Long/Wide Petal)    |            6.7 |           3.1 |            5.6 |           2.2 |            2 | Iris-virginica   |                      0.0716 |

## 5. Clustering vs. Classification Comparison (M5)
| Model                    | Paradigm                  | Uses_Labels   | CV_Accuracy   |   Test_or_Aligned_Accuracy |   F1_Macro |    ARI | Silhouette   |
|:-------------------------|:--------------------------|:--------------|:--------------|---------------------------:|-----------:|-------:|:-------------|
| K-Means (MinMaxScaler)   | Unsupervised Clustering   | No            | -             |                     0.8792 |     0.8778 | 0.7019 | 0.4909       |
| K-Means (StandardScaler) | Unsupervised Clustering   | No            | -             |                     0.8389 |     0.8382 | 0.6303 | 0.4627       |
| Logistic Regression      | Supervised Classification | Yes           | 0.9662        |                     0.9333 |     0.9333 | 0.8067 | -            |
| KNN Classifier (k=5)     | Supervised Classification | Yes           | 0.9531        |                     0.9333 |     0.9327 | 0.8082 | -            |
