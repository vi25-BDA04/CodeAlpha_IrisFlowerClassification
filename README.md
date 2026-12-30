# CodeAlpha - Iris Flower Classification (Task 1)

This project classifies **Iris flower species** (`setosa`, `versicolor`, `virginica`) from sepal and petal measurements using **Scikit-learn**.

> Completed as Task 1 for the **CodeAlpha Data Science Internship**.

---

## Project Structure

```text
CodeAlpha_IrisFlowerClassification/
├── data/
│   └── iris.csv                        # Saved copy of the Iris dataset
├── outputs/
│   ├── 01_pairplot.png                 # Pairwise feature scatter & KDE plots
│   ├── 02_feature_distributions.png    # Box + strip plots by species
│   ├── 03_correlation_heatmap.png      # Feature correlation matrix
│   ├── 04_model_comparison.png         # 5-fold CV vs. test accuracy
│   ├── 05_confusion_matrix.png         # Confusion matrix for best model
│   ├── 06_feature_importance.png       # Random Forest feature importances
│   ├── best_iris_model.joblib          # Saved best model (StandardScaler + SVM)
│   └── metrics_summary.json            # Saved metrics summary
├── Iris_Flower_Classification.ipynb    # Step-by-step notebook with outputs
├── iris_classification.py              # Main Python script
├── requirements.txt                    # Python dependencies
├── README.md                           # Project notes
└── DOCUMENTATION.md                    # Full step-by-step documentation
```

---

## Dataset Overview

Loaded directly from `sklearn.datasets.load_iris(as_frame=True)`:

- **Samples:** 150 flowers (50 `setosa`, 50 `versicolor`, 50 `virginica`)
- **Features (4 numeric, in cm):** `sepal_length_cm`, `sepal_width_cm`, `petal_length_cm`, `petal_width_cm`
- **Target:** `species` (`setosa`, `versicolor`, `virginica`)
- **Missing values:** 0
- **Duplicate rows:** 1 exact duplicate (rows `101` and `142`; kept to match the standard 150-row dataset)

| Species | Sepal Length (mean) | Sepal Width (mean) | Petal Length (mean) | Petal Width (mean) |
| :--- | :---: | :---: | :---: | :---: |
| `setosa` | 5.01 cm | 3.43 cm | 1.46 cm | 0.25 cm |
| `versicolor` | 5.94 cm | 2.77 cm | 4.26 cm | 1.33 cm |
| `virginica` | 6.59 cm | 2.97 cm | 5.55 cm | 2.03 cm |

---

## Steps Followed

1. **Exploratory Data Analysis (EDA):** Checked summary statistics, class balance, missing values, duplicates, plots, and correlations.
2. **Train/Test Split:** Stratified 80/20 split (`120` training samples, `30` test samples) with `random_state=42`.
3. **Feature Scaling:** Put `StandardScaler` inside a Scikit-learn `Pipeline` for Logistic Regression, KNN, and SVM so scaling only uses training data.
4. **Model Comparison:** Tested 5 classifiers using **5-fold Stratified Cross-Validation** on the training set and checked their final scores on the test set.
5. **Saving the Model:** Picked the best model by CV score (`Support Vector Machine (RBF)`), saved it with `joblib`, and tested it on a few new flower measurements.

---

## Results

### Model Comparison

| Model | 5-Fold CV Accuracy (Train) | CV Std | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Support Vector Machine (RBF)** | **96.67%** | ±1.67% | **96.67%** | **96.66%** |
| Logistic Regression | 95.83% | ±2.64% | 93.33% | 93.33% |
| K-Nearest Neighbors (`k=5`) | 95.83% | ±2.64% | 93.33% | 93.27% |
| Random Forest | 95.00% | ±3.12% | 90.00% | 89.97% |
| Decision Tree (`max_depth=4`) | 94.17% | ±2.04% | 93.33% | 93.33% |

### Best Model (`Support Vector Machine (RBF)`) — Test Set Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `setosa` | 1.0000 | 1.0000 | 1.0000 | 10 |
| `versicolor` | 1.0000 | 0.9000 | 0.9474 | 10 |
| `virginica` | 0.9091 | 1.0000 | 0.9524 | 10 |
| **Accuracy** | | | **0.9667** | **30** |

Only **1 out of 30** test flowers was misclassified: row `77` (actual: `versicolor`, predicted: `virginica`, with `petal_length_cm=5.0` and `petal_width_cm=1.7`), right in the natural overlap region between those two species.

---

## Key Insights

- **Petal features dominate classification:** Random Forest feature importances rank `petal_length_cm` (**45.4%**) and `petal_width_cm` (**41.2%**) as accounting for **86.6%** of the predictive power, while sepal width accounts for just **1.8%**.
- **Strong linear correlation:** `petal_length_cm` and `petal_width_cm` are strongly correlated (*r* = **0.96**).
- **`setosa` is linearly separable:** Across all models, `setosa` separates cleanly with smaller petals and wider sepals (`10/10` test recall and precision).
- **`versicolor` vs. `virginica` is the only challenge:** Minor boundary overlap explains the single misclassification in the test set.

---

## How to Run

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script (or open `Iris_Flower_Classification.ipynb` in Jupyter / VS Code):
   ```bash
   python iris_classification.py
   ```
3. All plots, `metrics_summary.json`, and `best_iris_model.joblib` are saved in `outputs/`.

### Loading the Saved Model for Inference

```python
import joblib
import pandas as pd

model = joblib.load("outputs/best_iris_model.joblib")
species = ["setosa", "versicolor", "virginica"]

new_flower = pd.DataFrame(
    [[5.0, 3.4, 1.5, 0.2]],
    columns=["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"],
)
pred_idx = model.predict(new_flower)[0]
print("Predicted species:", species[pred_idx])
```
