"""
HealthSathi model training and fair comparison.

Workflow:
1. Filter source-derived classes with too few records for stratified splits.
2. Split into train / validation / test (60% / 20% / 20%).
3. Fit TF-IDF on training text only.
4. Select the algorithm using validation weighted F1.
5. Refit the selected algorithm on train + validation.
6. Evaluate the selected final model once on the held-out test set.

The four-model comparison in model_metrics.json is VALIDATION performance.
Final held-out test performance is stored in model_metadata.json.
"""

from __future__ import annotations

import json
import os
import time
import hashlib
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from src.data_processor import PROJECT_ROOT, resolve_path, NLP_STOP_WORDS


def _metrics(y_true, y_pred, labels, class_names):
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision (Weighted)": round(float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ), 4),
        "Recall (Weighted)": round(float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ), 4),
        "F1-Score (Weighted)": round(float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ), 4),
        "F1-Score (Macro)": round(float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ), 4),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_and_compare_models(
    csv_path="data/healthsathi_cleaned.csv",
    models_dir="models",
    plots_dir="plots",
    min_class_samples=10,
    random_state=42,
):
    csv_path = resolve_path(csv_path)
    models_dir = resolve_path(models_dir)
    plots_dir = resolve_path(plots_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {csv_path}. Run data_processor.py first."
        )

    df = pd.read_csv(csv_path)
    required = {"question", "medical_category"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {sorted(required)}")

    df = df.dropna(subset=["question", "medical_category"]).copy()
    df["question"] = df["question"].astype(str).str.strip()
    df = df[df["question"].ne("")]

    counts = df["medical_category"].value_counts()
    valid_categories = counts[counts >= min_class_samples].index
    filtered = df[df["medical_category"].isin(valid_categories)].copy()

    if filtered.empty or filtered["medical_category"].nunique() < 2:
        raise ValueError(
            "At least two medical_category classes with sufficient samples "
            "are required. Lower min_class_samples only after inspecting counts."
        )

    X = filtered["question"].reset_index(drop=True)
    y_text = filtered["medical_category"].reset_index(drop=True)

    # 60/20/20 split. Every retained class must have >=10 rows.
    X_train, X_temp, y_train_text, y_temp_text = train_test_split(
        X, y_text, test_size=0.40, random_state=random_state,
        stratify=y_text
    )
    X_val, X_test, y_val_text, y_test_text = train_test_split(
        X_temp, y_temp_text, test_size=0.50, random_state=random_state,
        stratify=y_temp_text
    )

    label_encoder = LabelEncoder()
    label_encoder.fit(y_text)
    y_train = label_encoder.transform(y_train_text)
    y_val = label_encoder.transform(y_val_text)
    y_test = label_encoder.transform(y_test_text)

    class_ids = list(range(len(label_encoder.classes_)))
    class_names = list(label_encoder.classes_)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
        stop_words=sorted(NLP_STOP_WORDS),
        min_df=1,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)

    candidate_models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, C=2.0, random_state=random_state
        ),
        "Linear SVC": LinearSVC(
            C=1.0, random_state=random_state, max_iter=5000
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=30,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    validation_results = {}
    fitted_candidates = {}

    print(f"Rows used for modelling: {len(filtered)}")
    print(
        f"Train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}"
    )
    print(f"Retained classes: {len(class_names)}")
    print("Class labels are mapped from source; inspect this assumption in the report.")

    for name, model in candidate_models.items():
        started = time.perf_counter()
        model.fit(X_train_vec, y_train)
        duration = round(time.perf_counter() - started, 3)
        predictions = model.predict(X_val_vec)

        result = _metrics(y_val, predictions, class_ids, class_names)
        result["Training Time (s)"] = duration
        validation_results[name] = result
        fitted_candidates[name] = model

        print(
            f"{name}: validation accuracy={result['Accuracy']:.4f}, "
            f"weighted F1={result['F1-Score (Weighted)']:.4f}"
        )

    # Selection happens on validation data, not the held-out test set.
    best_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["F1-Score (Weighted)"],
            validation_results[name]["F1-Score (Macro)"],
        ),
    )

    # Refit vectorizer and chosen algorithm on train + validation.
    X_train_val = pd.concat([X_train, X_val], ignore_index=True)
    y_train_val = np.concatenate([y_train, y_val])

    final_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
        stop_words=sorted(NLP_STOP_WORDS),
        min_df=1,
    )
    X_train_val_vec = final_vectorizer.fit_transform(X_train_val)
    X_test_vec = final_vectorizer.transform(X_test)

    final_model = candidate_models[best_name]
    final_model.fit(X_train_val_vec, y_train_val)
    test_predictions = final_model.predict(X_test_vec)
    test_metrics = _metrics(y_test, test_predictions, class_ids, class_names)

    # Save compatible artifact names used by the existing chatbot.
    joblib.dump(final_model, models_dir / "classification_model.joblib")
    joblib.dump(final_vectorizer, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(label_encoder, models_dir / "label_encoder.joblib")

    # Existing dashboard can continue reading the four model names and metrics.
    metrics_path = models_dir / "model_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(validation_results, handle, indent=2, ensure_ascii=False)

    metadata = {
        "best_model": best_name,
        "selection_metric": "Validation weighted F1; macro F1 used as tie-breaker",
        "split": {
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "random_state": int(random_state),
        },
        "minimum_class_samples": int(min_class_samples),
        "excluded_rare_categories": {
            str(category): int(count)
            for category, count in counts[counts < min_class_samples].items()
        },
        "retained_classes": class_names,
        "label_definition": (
            "medical_category is derived from the dataset source mapping. "
            "It is not necessarily an independently verified medical specialty."
        ),
        "test_metrics": test_metrics,
        "dataset_sha256": _file_sha256(csv_path),
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    # Save final test predictions for audit.
    pd.DataFrame({
        "question": X_test.reset_index(drop=True),
        "actual_category": label_encoder.inverse_transform(y_test),
        "predicted_category": label_encoder.inverse_transform(test_predictions),
    }).to_csv(models_dir / "test_predictions.csv", index=False)

    # Validation comparison chart for all four algorithms.
    comparison_rows = []
    for name, result in validation_results.items():
        comparison_rows.append({
            "Model": name,
            "Accuracy": result["Accuracy"] * 100,
            "Weighted F1": result["F1-Score (Weighted)"] * 100,
        })
    comparison_df = pd.DataFrame(comparison_rows)
    melted = comparison_df.melt(
        id_vars="Model", var_name="Metric", value_name="Score (%)"
    )

    plt.figure(figsize=(11, 6))
    ax = sns.barplot(
        data=melted, x="Model", y="Score (%)", hue="Metric"
    )
    ax.set_ylim(0, 105)
    ax.set_title("Validation Model Comparison: Accuracy vs Weighted F1")
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("Algorithm")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison.png", dpi=250)
    plt.close()

    # Confusion matrix is for the final champion on the held-out test set.
    cm = confusion_matrix(y_test, test_predictions, labels=class_ids)
    plt.figure(figsize=(12, 9))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Held-out Test Confusion Matrix: {best_name}")
    plt.xlabel("Predicted category")
    plt.ylabel("Actual category")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=250)
    plt.close()

    print(f"\nSelected model: {best_name}")
    print(f"Held-out test accuracy: {test_metrics['Accuracy']:.4f}")
    print(f"Held-out test macro F1: {test_metrics['F1-Score (Macro)']:.4f}")
    print(f"Saved model artifacts to: {models_dir}")
    return validation_results


if __name__ == "__main__":
    train_and_compare_models()
