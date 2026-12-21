"""Breast cancer classification with Logistic Regression and Random Forest.

Dataset: scikit-learn's built-in Breast Cancer Wisconsin (Diagnostic) dataset.
Target: 0 = malignant, 1 = benign.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
    }

    results = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        predictions[name] = y_pred
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(
                y_test,
                y_pred,
                target_names=["malignant", "benign"],
                output_dict=True,
            ),
        }

    (BASE_DIR / "results.json").write_text(json.dumps(results, indent=2))

    # Feature importance from Random Forest
    rf = models["Random Forest"]
    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    importance.head(10).to_csv(BASE_DIR / "top_features.csv", header=["importance"])

    plt.figure(figsize=(9, 5))
    importance.head(10).sort_values().plot(kind="barh")
    plt.title("Top 10 Features — Random Forest")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "feature_importance.png", dpi=160)
    plt.close()

    print(f"Dataset shape: {X.shape}")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    for name, result in results.items():
        print(f"{name}: accuracy={result['accuracy']:.4f}, ROC-AUC={result['roc_auc']:.4f}")
        print(f"Confusion matrix: {result['confusion_matrix']}")


if __name__ == "__main__":
    main()
