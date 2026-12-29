
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.dataset_loader import load_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "baselines"
REPORT_DIR = PROJECT_ROOT / "reports" / "baselines"

RANDOM_STATE = 42


def build_models() -> dict:
    """Create reproducible baseline classifiers."""

    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "svm": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_model(model, X, y, class_labels):
    """Calculate classification metrics and confusion matrix."""

    predictions = model.predict(X)

    metrics = {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(
            f1_score(y, predictions, average="macro")
        ),
        "weighted_f1": float(
            f1_score(y, predictions, average="weighted")
        ),
    }

    report = classification_report(
        y,
        predictions,
        labels=class_labels,
        zero_division=0,
        output_dict=True,
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=class_labels,
    )

    return metrics, report, matrix


def save_json(data: dict, path: Path) -> None:
    """Save a dictionary as formatted JSON."""

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading speaker-independent experiment...")

    datasets = load_experiment("speaker_independent")

    X_train = datasets["train"]["X"]
    y_train = datasets["train"]["y"]

    X_val = datasets["validation"]["X"]
    y_val = datasets["validation"]["y"]

    class_labels = sorted(np.unique(y_train).tolist())

    if set(np.unique(y_val)) != set(class_labels):
        raise ValueError(
            "Training and validation sets do not contain "
            "the same emotion classes."
        )

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Feature dimensions: {X_train.shape[1]}")
    print(f"Emotion classes: {class_labels}")

    models = build_models()

    results = []
    best_model_name = None
    best_macro_f1 = -1.0

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        metrics, report, matrix = evaluate_model(
            model,
            X_val,
            y_val,
            class_labels,
        )

        print("Validation results:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")

        # Save the trained model.
        model_path = MODEL_DIR / f"{model_name}.joblib"
        joblib.dump(model, model_path)

        # Save the detailed classification report.
        report_path = REPORT_DIR / f"{model_name}_classification.json"
        save_json(report, report_path)

        # Save the confusion matrix.
        matrix_path = REPORT_DIR / f"{model_name}_confusion_matrix.csv"

        pd.DataFrame(
            matrix,
            index=class_labels,
            columns=class_labels,
        ).to_csv(matrix_path)

        results.append({
            "model": model_name,
            **metrics,
        })

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_model_name = model_name

    # Save comparison results.
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        "macro_f1",
        ascending=False,
    )

    results_path = REPORT_DIR / "baseline_comparison.csv"
    results_df.to_csv(results_path, index=False)

    # Save the validation-selected model information.
    save_json(
        {
            "experiment": "speaker_independent",
            "selection_metric": "validation_macro_f1",
            "best_model": best_model_name,
            "best_validation_macro_f1": best_macro_f1,
            "random_state": RANDOM_STATE,
            "feature_dimension": X_train.shape[1],
            "training_samples": len(X_train),
            "validation_samples": len(X_val),
            "test_set_used": False,
        },
        REPORT_DIR / "best_model.json",
    )

    print("\n" + "=" * 45)
    print("BASELINE MODEL COMPARISON")
    print("=" * 45)
    print(results_df.to_string(index=False))

    print(f"\nBest validation model: {best_model_name}")
    print(f"Validation macro F1: {best_macro_f1:.4f}")

    print(f"\nModels saved to: {MODEL_DIR}")
    print(f"Reports saved to: {REPORT_DIR}")

    print("\nThe test set has NOT been used.")


if __name__ == "__main__":
    main()
