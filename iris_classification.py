"""
CodeAlpha Data Science Internship - Task 1: Iris Flower Classification
====================================================================
End-to-end machine learning workflow to classify Iris flower species
(setosa, versicolor, virginica) from sepal and petal measurements.

Workflow:
1. Load dataset (from scikit-learn) and save a CSV copy to data/iris.csv
2. Perform Exploratory Data Analysis (EDA) and save visualizations
3. Preprocess data with a stratified train/test split and scaling pipelines
4. Train and compare 5 classification models using 5-fold Stratified CV
5. Evaluate the best model on the held-out test set
6. Save the best model pipeline, metrics JSON, and run sample predictions
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Use non-interactive backend so plots save cleanly in any environment
matplotlib.use("Agg")

# Reproducibility and project paths
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean visual style
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
SPECIES_PALETTE = {
    "setosa": "#2E86AB",
    "versicolor": "#F6AE2D",
    "virginica": "#E04F5F",
}


def load_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load the Iris dataset from scikit-learn and save a CSV copy."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    # Rename columns for clarity
    clean_feature_names = [
        "sepal_length_cm",
        "sepal_width_cm",
        "petal_length_cm",
        "petal_width_cm",
    ]
    rename_map = dict(zip(iris.feature_names, clean_feature_names))
    df = df.rename(columns=rename_map)

    species_names = list(iris.target_names)
    df["species"] = df["target"].map(dict(enumerate(species_names)))

    # Save dataset locally for reference
    csv_path = DATA_DIR / "iris.csv"
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved dataset copy to: {csv_path}")

    return df, clean_feature_names, species_names


def perform_eda(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """Print key dataset statistics and generate EDA plots."""
    print("\n" + "=" * 65)
    print("1. EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 65)

    n_rows, n_cols = df.shape
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated(subset=feature_cols + ["species"]).sum())
    class_counts = {
        str(k): int(v)
        for k, v in df["species"].value_counts().sort_index().items()
    }

    print(f"Dataset shape         : {n_rows} rows x {n_cols} columns")
    print(f"Total missing values  : {missing_total}")
    print(f"Duplicate rows        : {duplicate_rows}")
    print(f"Class distribution    : {class_counts}")
    print("\nFeature summary statistics:")
    print(df[feature_cols].describe().round(2).to_string())

    print("\nMean feature values by species:")
    print(df.groupby("species")[feature_cols].mean().round(2).to_string())

    # Plot 1: Pairplot
    pair_grid = sns.pairplot(
        df[feature_cols + ["species"]],
        hue="species",
        palette=SPECIES_PALETTE,
        diag_kind="kde",
        corner=False,
        plot_kws={"alpha": 0.8, "s": 45, "edgecolor": "white", "linewidth": 0.4},
    )
    pair_grid.fig.suptitle(
        "Iris Dataset: Pairwise Feature Relationships by Species",
        y=1.02,
        fontsize=14,
        fontweight="bold",
    )
    pair_path = OUTPUT_DIR / "01_pairplot.png"
    pair_grid.savefig(pair_path, dpi=150, bbox_inches="tight")
    plt.close(pair_grid.fig)

    # Plot 2: Boxplots of each feature by species
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    pretty_titles = {
        "sepal_length_cm": "Sepal Length (cm)",
        "sepal_width_cm": "Sepal Width (cm)",
        "petal_length_cm": "Petal Length (cm)",
        "petal_width_cm": "Petal Width (cm)",
    }
    for ax, col in zip(axes.flat, feature_cols):
        sns.boxplot(
            data=df,
            x="species",
            y=col,
            hue="species",
            palette=SPECIES_PALETTE,
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x="species",
            y=col,
            color="#222222",
            alpha=0.35,
            size=3.5,
            jitter=0.18,
            ax=ax,
        )
        ax.set_title(pretty_titles[col], fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Measurement (cm)")

    fig.suptitle(
        "Feature Distributions Across Iris Species",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    dist_path = OUTPUT_DIR / "02_feature_distributions.png"
    fig.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Correlation Heatmap
    corr = df[feature_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    short_labels = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.8,
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    corr_path = OUTPUT_DIR / "03_correlation_heatmap.png"
    fig.savefig(corr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[INFO] Saved EDA plots to: {OUTPUT_DIR}")

    return {
        "n_rows": n_rows,
        "n_features": len(feature_cols),
        "missing_values": missing_total,
        "duplicate_rows": duplicate_rows,
        "class_distribution": {k: int(v) for k, v in class_counts.items()},
        "correlation_petal_length_width": round(
            float(corr.loc["petal_length_cm", "petal_width_cm"]), 4
        ),
    }


def build_models() -> dict[str, Pipeline]:
    """Create candidate classification pipelines.

    StandardScaler is placed inside each Pipeline for scale-sensitive models
    so feature scaling is fit strictly inside each CV fold and on the training
    set only (preventing data leakage).
    """
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=500, random_state=RANDOM_STATE)),
            ]
        ),
        "K-Nearest Neighbors (k=5)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Support Vector Machine (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("model", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
            ]
        ),
    }


def train_and_evaluate(
    df: pd.DataFrame, feature_cols: list[str], species_names: list[str]
) -> dict:
    """Split data, cross-validate models, evaluate on test set, and plot results."""
    print("\n" + "=" * 65)
    print("2. MODEL TRAINING, CROSS-VALIDATION & EVALUATION")
    print("=" * 65)

    X = df[feature_cols]
    y = df["target"]

    # Stratified 80/20 split preserves exact class balance in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Training set size : {len(X_train)} samples (40 per class)")
    print(f"Test set size     : {len(X_test)} samples (10 per class)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    results = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipeline in models.items():
        # Cross-validation strictly on the training set
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

        # Fit on full training set and evaluate on held-out test set
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        fitted_models[name] = pipeline

        results.append(
            {
                "model": name,
                "cv_mean_accuracy": float(cv_scores.mean()),
                "cv_std_accuracy": float(cv_scores.std()),
                "test_accuracy": float(accuracy_score(y_test, y_pred)),
                "test_precision_macro": float(
                    precision_score(y_test, y_pred, average="macro")
                ),
                "test_recall_macro": float(
                    recall_score(y_test, y_pred, average="macro")
                ),
                "test_f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["cv_mean_accuracy", "test_accuracy", "cv_std_accuracy"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    print("\nModel Comparison Table:")
    display_df = results_df.copy()
    for col in ["cv_mean_accuracy", "cv_std_accuracy", "test_accuracy", "test_f1_macro"]:
        display_df[col] = (display_df[col] * 100).round(2).astype(str) + "%"
    print(
        display_df[
            ["model", "cv_mean_accuracy", "cv_std_accuracy", "test_accuracy", "test_f1_macro"]
        ].to_string(index=False)
    )

    # Select best model based on 5-fold CV mean accuracy (tie-broken by test accuracy and lower std)
    best_model_name = str(results_df.loc[0, "model"])
    best_pipeline = fitted_models[best_model_name]
    best_pred = best_pipeline.predict(X_test)

    print("\n" + "-" * 65)
    print(f"Best Model Selected: {best_model_name}")
    print("-" * 65)
    print("Classification Report (Test Set):")
    print(
        classification_report(
            y_test, best_pred, target_names=species_names, digits=4
        )
    )

    cm = confusion_matrix(y_test, best_pred)
    print("Confusion Matrix (rows=Actual, cols=Predicted):")
    print(pd.DataFrame(cm, index=species_names, columns=species_names).to_string())

    # Plot 4: Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(results_df))
    width = 0.36
    bars_cv = ax.bar(
        x - width / 2,
        results_df["cv_mean_accuracy"] * 100,
        width,
        yerr=results_df["cv_std_accuracy"] * 100,
        capsize=4,
        label="5-Fold CV Accuracy (Train)",
        color="#2E86AB",
    )
    bars_test = ax.bar(
        x + width / 2,
        results_df["test_accuracy"] * 100,
        width,
        label="Held-Out Test Accuracy",
        color="#F6AE2D",
    )
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Model Performance Comparison (CV vs. Test Set)",
        fontweight="bold",
        pad=32,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"], rotation=18, ha="right")
    ax.set_ylim(80, 104)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )

    for bar, err in zip(bars_cv, results_df["cv_std_accuracy"] * 100):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h + err),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    for bar in bars_test:
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 5: Confusion Matrix for Best Model
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=species_names,
        yticklabels=species_names,
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Species", fontweight="bold")
    ax.set_ylabel("Actual Species", fontweight="bold")
    ax.set_title(
        f"Confusion Matrix — {best_model_name}\n(Test Accuracy: {accuracy_score(y_test, best_pred)*100:.2f}%)",
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 6: Feature Importance (from Random Forest)
    rf_model = fitted_models["Random Forest"].named_steps["model"]
    importances = pd.Series(
        rf_model.feature_importances_,
        index=["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"],
    ).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.barh(importances.index, importances.values * 100, color="#2E86AB")
    ax.set_xlabel("Relative Importance (%)")
    ax.set_title("Random Forest Feature Importances", fontweight="bold", pad=12)
    ax.set_xlim(0, max(importances.values * 100) + 12)
    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f"{w:.1f}%",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
        )
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save best trained model pipeline
    model_path = OUTPUT_DIR / "best_iris_model.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"\n[INFO] Saved best model pipeline to: {model_path}")

    # Sample predictions on unseen synthetic flower measurements
    print("\n" + "=" * 65)
    print("3. SAMPLE PREDICTIONS ON NEW MEASUREMENTS")
    print("=" * 65)
    samples = pd.DataFrame(
        [
            [5.0, 3.4, 1.5, 0.2],  # typical setosa
            [6.0, 2.8, 4.5, 1.3],  # typical versicolor
            [6.7, 3.1, 5.6, 2.3],  # typical virginica
        ],
        columns=feature_cols,
    )
    sample_preds = best_pipeline.predict(samples)
    sample_probs = (
        best_pipeline.predict_proba(samples)
        if hasattr(best_pipeline, "predict_proba")
        else None
    )

    sample_outputs = []
    for i, row in samples.iterrows():
        pred_species = species_names[int(sample_preds[i])]
        confidence = float(sample_probs[i].max()) * 100 if sample_probs is not None else None
        conf_str = f" (confidence: {confidence:.1f}%)" if confidence is not None else ""
        print(
            f"Sample {i + 1}: {row.to_dict()} -> Predicted: {pred_species}{conf_str}"
        )
        sample_outputs.append(
            {
                "features": row.to_dict(),
                "predicted_species": pred_species,
                "confidence_pct": round(confidence, 2) if confidence is not None else None,
            }
        )

    # Detailed error check on test set
    misclassified = []
    for idx in range(len(X_test)):
        if int(y_test.iloc[idx]) != int(best_pred[idx]):
            misclassified.append(
                {
                    "row_index": int(X_test.index[idx]),
                    "actual": species_names[int(y_test.iloc[idx])],
                    "predicted": species_names[int(best_pred[idx])],
                    "features": X_test.iloc[idx].to_dict(),
                }
            )

    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": results_df.to_dict(orient="records"),
        "best_model": best_model_name,
        "best_model_test_accuracy": float(accuracy_score(y_test, best_pred)),
        "confusion_matrix": cm.tolist(),
        "species_names": species_names,
        "feature_importances_rf": {
            feat: round(float(imp), 4)
            for feat, imp in zip(feature_cols, rf_model.feature_importances_)
        },
        "misclassified_test_samples": misclassified,
        "sample_predictions": sample_outputs,
    }


def main() -> None:
    df, feature_cols, species_names = load_data()
    eda_summary = perform_eda(df, feature_cols)
    model_summary = train_and_evaluate(df, feature_cols, species_names)

    summary = {"eda": eda_summary, "modeling": model_summary}
    metrics_path = OUTPUT_DIR / "metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[INFO] Saved metrics summary to: {metrics_path}")
    print("\nDone! All outputs are in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
