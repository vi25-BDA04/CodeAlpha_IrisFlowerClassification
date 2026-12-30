# Project Documentation: Iris Flower Classification (Task 1)

**Internship:** CodeAlpha Data Science Internship
**Task:** Task 1 - Iris Flower Classification
**Project Folder:** `CodeAlpha_IrisFlowerClassification/`

---

## 1. Objective

The goal of this task is to build a supervised machine learning classification model that predicts the species of an Iris flower (`setosa`, `versicolor`, or `virginica`) from four physical measurements (in centimeters):

- Sepal length (`sepal_length_cm`)
- Sepal width (`sepal_width_cm`)
- Petal length (`petal_length_cm`)
- Petal width (`petal_width_cm`)

Alongside training the model, the project covers exploratory data analysis (EDA), data quality checks, proper train/test splitting, feature scaling, comparing multiple classifiers with cross-validation, evaluating errors, and saving the final model for reuse.

---

## 2. Tools & Environment

| Tool / Library | Version | Purpose |
| :--- | :---: | :--- |
| Python | 3.13.7 | Core programming language |
| `numpy` | 2.4.2 | Numerical arrays and calculations |
| `pandas` | 2.3.3 | Loading, inspecting, and manipulating tabular data |
| `matplotlib` | 3.10.8 | Saving and customizing plots |
| `seaborn` | 0.13.2 | Statistical visualizations (pairplot, boxplots, heatmaps) |
| `scikit-learn` | 1.8.0 | Dataset, scaling, pipelines, CV, classifiers, and metrics |
| `joblib` | 1.5.2 | Saving and loading the trained model pipeline |

---

## 3. Project Files & Folder Structure

```text
CodeAlpha_IrisFlowerClassification/
├── data/
│   └── iris.csv                        # Local CSV copy of the Iris dataset
├── outputs/
│   ├── 01_pairplot.png                 # Pairwise scatter plots & KDE curves
│   ├── 02_feature_distributions.png    # Box plots + data points per species
│   ├── 03_correlation_heatmap.png      # Correlation matrix heatmap
│   ├── 04_model_comparison.png         # 5-fold CV vs. test accuracy chart
│   ├── 05_confusion_matrix.png         # Confusion matrix for best model
│   ├── 06_feature_importance.png       # Random Forest feature importances
│   ├── best_iris_model.joblib          # Saved pipeline (StandardScaler + RBF SVM)
│   └── metrics_summary.json            # Full saved results in JSON format
├── Iris_Flower_Classification.ipynb    # Executed step-by-step notebook
├── iris_classification.py              # Standalone end-to-end Python script
├── requirements.txt                    # Python package list
├── README.md                           # Short project overview for GitHub
└── DOCUMENTATION.md                    # Full task documentation (this file)
```

---

## 4. Dataset Description & Quality Checks

The dataset is loaded directly from `sklearn.datasets.load_iris(as_frame=True)` and saved to `data/iris.csv` for easy viewing.

- **Shape:** 150 rows x 6 columns
  - 4 numeric feature columns (`float64`): `sepal_length_cm`, `sepal_width_cm`, `petal_length_cm`, `petal_width_cm`
  - 1 numeric target column (`int64`): `0` (`setosa`), `1` (`versicolor`), `2` (`virginica`)
  - 1 readable species column (`object`): `setosa`, `versicolor`, `virginica`
- **Row order:** Sorted by species in the raw dataset (first 5 rows are `setosa`, last 5 rows are `virginica`), which makes shuffling necessary before splitting.
- **Missing values:** 0 across all columns (no imputation required).
- **Duplicate rows:** 1 exact duplicate (`row 142` matches `row 101`, both `virginica` with `5.8, 2.7, 5.1, 1.9`). Kept to stay consistent with the standard 150-row Iris dataset.
- **Class balance:** Exactly balanced with 50 samples per species (`setosa`: 50, `versicolor`: 50, `virginica`: 50). Because all classes have equal size, accuracy is a fair primary metric alongside precision, recall, and F1-score.

---

## 5. Exploratory Data Analysis (EDA)

### 5.1 Overall Feature Summary

| Feature | Mean | Std | Min | 25% | 50% (Median) | 75% | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sepal_length_cm` | 5.84 | 0.83 | 4.30 | 5.10 | 5.80 | 6.40 | 7.90 |
| `sepal_width_cm` | 3.06 | 0.44 | 2.00 | 2.80 | 3.00 | 3.30 | 4.40 |
| `petal_length_cm` | 3.76 | 1.77 | 1.00 | 1.60 | 4.35 | 5.10 | 6.90 |
| `petal_width_cm` | 1.20 | 0.76 | 0.10 | 0.30 | 1.30 | 1.80 | 2.50 |

### 5.2 Mean Measurements by Species

| Species | Sepal Length (cm) | Sepal Width (cm) | Petal Length (cm) | Petal Width (cm) |
| :--- | :---: | :---: | :---: | :---: |
| `setosa` | 5.01 | 3.43 | 1.46 | 0.25 |
| `versicolor` | 5.94 | 2.77 | 4.26 | 1.33 |
| `virginica` | 6.59 | 2.97 | 5.55 | 2.03 |

### 5.3 Feature Correlations

| | Sepal Length | Sepal Width | Petal Length | Petal Width |
| :--- | :---: | :---: | :---: | :---: |
| **Sepal Length** | 1.00 | -0.12 | 0.87 | 0.82 |
| **Sepal Width** | -0.12 | 1.00 | -0.43 | -0.37 |
| **Petal Length** | 0.87 | -0.43 | 1.00 | 0.96 |
| **Petal Width** | 0.82 | -0.37 | 0.96 | 1.00 |

### 5.4 Key Visual Findings

From `01_pairplot.png`, `02_feature_distributions.png`, and `03_correlation_heatmap.png`:

1. **`setosa` is completely separable:** Its petals are much smaller (`1.46 x 0.25 cm` on average) and its sepals are noticeably wider (`3.43 cm`).
2. **`versicolor` and `virginica` overlap slightly:** There is a narrow overlap zone around petal length `4.5-5.1 cm` and petal width `1.4-1.8 cm`, which is where classification errors happen.
3. **Strong petal correlation:** `petal_length_cm` and `petal_width_cm` have a correlation of **`r = 0.96`** (`0.9629`), meaning longer petals are almost always wider.
4. **Weak negative sepal-width correlation:** `sepal_width_cm` correlates negatively with petal size (`-0.43` and `-0.37`) because `setosa` pairs short petals with wide sepals.

---

## 6. Data Splitting & Preprocessing

### 6.1 Stratified Train/Test Split

- **Split ratio:** 80% training (`120` rows) / 20% test (`30` rows)
- **Settings:** `stratify=y, random_state=42`
- **Class balance check:**
  - Training set: `40 setosa`, `40 versicolor`, `40 virginica`
  - Test set: `10 setosa`, `10 versicolor`, `10 virginica`

Stratifying ensures both sets keep the exact 1:1:1 species ratio, and shuffling breaks the sorted order of the original dataset.

### 6.2 Feature Scaling (`StandardScaler`)

Distance- and margin-based models (Logistic Regression, KNN, SVM) perform better when features are on the same scale. `StandardScaler` transforms each column using $z = (x - \mu) / \sigma$ so the training mean is `0` and standard deviation is `1`.

Example preview on the first 3 training rows:

| Row | Raw (`SL, SW, PL, PW`) | Scaled (`SL, SW, PL, PW`) |
| :---: | :---: | :---: |
| `8` | `4.4, 2.9, 1.4, 0.2` | `-1.722, -0.332, -1.346, -1.323` |
| `106` | `4.9, 2.5, 4.5, 1.7` | `-1.124, -1.228, 0.415, 0.652` |
| `76` | `6.8, 2.8, 4.8, 1.4` | `1.144, -0.556, 0.585, 0.257` |

During actual training and cross-validation, `StandardScaler` is placed inside a Scikit-learn `Pipeline` so the scaler only learns from the training fold (avoiding data leakage from validation or test samples).

---

## 7. Model Training & Comparison

Five classic classifiers were trained and evaluated using **5-fold Stratified Cross-Validation** on the 120 training samples, then evaluated once on the 30 unseen test samples:

| Model | Scaling | Key Hyperparameters | 5-Fold CV Accuracy | CV Std | Test Accuracy | Test Macro F1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Support Vector Machine (RBF)** | Yes | `kernel='rbf', probability=True` | **96.67%** | **±1.67%** | **96.67%** | **96.66%** |
| Logistic Regression | Yes | `max_iter=500` | 95.83% | ±2.64% | 93.33% | 93.33% |
| K-Nearest Neighbors | Yes | `n_neighbors=5` | 95.83% | ±2.64% | 93.33% | 93.27% |
| Random Forest | No | `n_estimators=200` | 95.00% | ±3.12% | 90.00% | 89.97% |
| Decision Tree | No | `max_depth=4` | 94.17% | ±2.04% | 93.33% | 93.33% |

*(Visualized in `outputs/04_model_comparison.png`)*

**Model Selection Rationale:**
The **Support Vector Machine (RBF)** was selected as the final model because it achieved:
- Highest mean 5-fold CV accuracy (`96.67%`)
- Lowest fold-to-fold standard deviation (`±1.67%`), meaning most consistent performance
- Highest test accuracy (`96.67%`, or 29 out of 30 flowers classified correctly)

Choosing the model based on CV score on the training set avoids tuning to the test set and keeps the final test score honest.

---

## 8. Final Model Evaluation & Error Analysis

### 8.1 Classification Report (`Support Vector Machine (RBF)`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `setosa` | 1.0000 | 1.0000 | 1.0000 | 10 |
| `versicolor` | 1.0000 | 0.9000 | 0.9474 | 10 |
| `virginica` | 0.9091 | 1.0000 | 0.9524 | 10 |
| **Accuracy** | | | **0.9667** | **30** |
| **Macro Avg** | 0.9697 | 0.9667 | 0.9666 | 30 |
| **Weighted Avg** | 0.9697 | 0.9667 | 0.9666 | 30 |

### 8.2 Confusion Matrix

| Actual \ Predicted | `setosa` | `versicolor` | `virginica` |
| :--- | :---: | :---: | :---: |
| **`setosa`** | **10** | 0 | 0 |
| **`versicolor`** | 0 | **9** | 1 |
| **`virginica`** | 0 | 0 | **10** |

*(Visualized in `outputs/05_confusion_matrix.png`)*

### 8.3 Misclassified Sample

Only **1 out of 30** test flowers was misclassified:

- **Row index:** `77`
- **Actual species:** `versicolor`
- **Predicted species:** `virginica`
- **Measurements:** `sepal_length_cm = 6.7`, `sepal_width_cm = 3.0`, `petal_length_cm = 5.0`, `petal_width_cm = 1.7`

This error makes sense biologically and visually: the flower's petal length (`5.0 cm`) and width (`1.7 cm`) sit right inside the overlap zone between larger `versicolor` and smaller `virginica` specimens.

---

## 9. Feature Importance Analysis

Using the trained Random Forest classifier (`outputs/06_feature_importance.png`):

| Feature | Relative Importance (%) |
| :--- | :---: |
| `petal_length_cm` | **45.38%** |
| `petal_width_cm` | **41.24%** |
| `sepal_length_cm` | 11.59% |
| `sepal_width_cm` | 1.79% |

**Takeaway:** Petal length and petal width together account for **86.62%** of the model's decision-making power. Sepal width adds very little signal on its own (`1.79%`).

---

## 10. Saving the Model & Sample Predictions

The best fitted pipeline (`StandardScaler` + `SVC`) is saved to `outputs/best_iris_model.joblib` using `joblib.dump()` and reloaded with `joblib.load()` to confirm it works end to end on raw flower measurements.

| Sepal Length | Sepal Width | Petal Length | Petal Width | Predicted Species | Confidence (%) |
| :---: | :---: | :---: | :---: | :--- | :---: |
| 5.0 | 3.4 | 1.5 | 0.2 | `setosa` | 97.19% |
| 6.0 | 2.8 | 4.5 | 1.3 | `versicolor` | 97.26% |
| 6.7 | 3.1 | 5.6 | 2.3 | `virginica` | 98.61% |

---

## 11. How to Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the script to regenerate all plots, metrics, and the saved model
python iris_classification.py
```

Or open `Iris_Flower_Classification.ipynb` in VS Code or Jupyter Notebook to inspect and run each step cell by cell.

---

## 12. Limitations & Possible Next Steps

- **Small dataset size:** With only 150 rows (30 in the test set), a single misclassified flower shifts test accuracy by `3.33%`. Cross-validation helps make model comparison more reliable.
- **Duplicate row:** Row `142` duplicates row `101`; removing it before splitting would be a good sensitivity check.
- **Further improvements:** Hyperparameter tuning with `GridSearchCV`, plotting 2D decision boundaries (using the two petal features), or building a simple Streamlit/Flask app to accept flower measurements from a user.

---

## 13. Suggested Video Explanation Outline (LinkedIn)

1. **Intro (15-20s):** State the internship, Task 1 goal, and the 3 Iris species.
2. **Dataset & EDA (45s):** Show `df.head()`, class balance, correlation heatmap, and pairplot (highlight why `setosa` separates cleanly and why petal size matters).
3. **Splitting & Scaling (30s):** Explain stratified 80/20 split and why `StandardScaler` goes inside a `Pipeline`.
4. **Model Comparison & Results (45s):** Show the comparison chart, explain why RBF SVM was selected (`96.67%` CV and test accuracy), and walk through the confusion matrix + row `77`.
5. **Predictions & Wrap-up (20s):** Show the saved model making 3 sample predictions and mention the GitHub repo link.
