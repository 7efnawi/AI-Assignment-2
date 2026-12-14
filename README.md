# Iris Flower Clustering & Classification Comparison (AI Assignment 2)

**Author:** Yousef Mahmoud Ibrahim Hefnawi (`20231397`, Section 4)  
**Course:** ICT - D - 414 Artificial Intelligence (Year 4)  
**Targeted Criteria:** `P7`, `P8`, `M5`, `M6`, `D3`

This project implements an end-to-end unsupervised clustering workflow using **K-Means** on the **UCI Iris Flower Dataset**, covering data auditing, preprocessing (`SimpleImputer`, duplicate removal, IQR outlier capping, `StandardScaler` vs. `MinMaxScaler`, and 2D PCA), optimal cluster selection (`K=2..8`), post-hoc alignment validation, new specimen categorization, and an empirical comparison against supervised classifiers (`Logistic Regression` and `KNN`).

## Project Files

- `iris_dataset.csv`: Exported 150-row UCI Iris dataset.
- `preprocessing.py`: Dataset loading, raw audit, duplicate removal, IQR outlier capping, and scaling/PCA pipelines (`M6`).
- `main.py`: K-Means modeling (`D3`), cluster profiling, unseen specimen categorization, and clustering vs. classification comparison (`M5`).
- `plots.py`: Generates 6 high-resolution figures in `outputs/plots/` (`P8`, `M5`, `M6`, `D3`).
- `test_pipeline.py`: Automated `pytest` verification suite covering preprocessing, clustering, supervised comparison, and plot generation.
- `outputs/results_summary.md`: Auto-generated summary of all verified experimental tables and metrics.
- `report/AI_Assignment_2_Report.md`: Complete academic report answering Tasks `P7`, `P8`, `M5`, `M6`, and `D3`.
- `build_report.py`: Compiles `report/AI_Assignment_2_Report.md` with embedded plots into `ICT_Y4_Artificial_Intelligence_4_Yousef_Mahmoud_Ibrahim_Hefnawi_20231397_Assignment2.pdf`.

## Setup & Running

1. Install dependencies (if using a fresh Python environment):
```bash
pip install -r requirements.txt
```

2. Run the clustering & comparison pipeline:
```bash
python main.py
```

3. Run the automated verification suite:
```bash
pytest -v
```

4. Rebuild the submission PDF report:
```bash
python build_report.py
```
