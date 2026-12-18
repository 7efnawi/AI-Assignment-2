# Iris Clustering vs. Classification — AI Assignment 2

End-to-end unsupervised learning workflow: **K-Means clustering** on the UCI Iris dataset, validated against supervised classifiers (**Logistic Regression** and **KNN**) to compare what clustering discovers on its own vs. what labeled training achieves.

**Author:** Yousef Mahmoud Ibrahim Hefnawi
**Course:** ICT-D-414 Artificial Intelligence (Year 4) · Criteria: `P7`, `P8`, `M5`, `M6`, `D3`

## Highlights

- **Data audit & preprocessing** — missing-value imputation (`SimpleImputer`), duplicate removal, IQR outlier capping
- **Scaling & dimensionality** — `StandardScaler` vs. `MinMaxScaler` comparison, 2D PCA projection
- **Optimal K selection** — K-Means evaluated for `K=2..8`, with cluster profiling
- **Post-hoc validation** — clusters aligned to true species after fitting to measure agreement
- **New specimen categorization** — classifying unseen flowers with the trained pipeline
- **Clustering vs. classification** — empirical comparison against Logistic Regression and KNN
- **Verified** — automated `pytest` suite covering preprocessing, modeling, comparison, and plot generation; 6 publication-quality figures

Full metrics and experimental tables are in [`outputs/results_summary.md`](outputs/results_summary.md), and the complete academic report is in [`report/AI_Assignment_2_Report.md`](report/AI_Assignment_2_Report.md).

## Project Files

| File | Description |
|------|-------------|
| `iris_dataset.csv` | Exported 150-row UCI Iris dataset |
| `preprocessing.py` | Loading, audit, deduplication, IQR capping, scaling/PCA pipelines |
| `main.py` | K-Means modeling, cluster profiling, specimen categorization, classifier comparison |
| `plots.py` | Generates 6 high-resolution figures in `outputs/plots/` |
| `test_pipeline.py` | Pytest verification suite |
| `outputs/results_summary.md` | Auto-generated summary of verified results |
| `report/AI_Assignment_2_Report.md` | Full report (Tasks P7, P8, M5, M6, D3) |
| `build_report.py` | Compiles the report + plots into the submission PDF |

## Setup & Running

```bash
pip install -r requirements.txt

python main.py        # clustering & comparison pipeline
pytest -v             # verification suite
python build_report.py  # rebuild the submission PDF report
```
