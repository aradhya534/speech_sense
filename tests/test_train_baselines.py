
import numpy as np

from src.models.train_baselines import (
    build_models,
    evaluate_model,
)


def test_build_models():
    models = build_models()

    assert set(models.keys()) == {
        "logistic_regression",
        "svm",
        "random_forest",
    }


def test_evaluate_model():
    X = np.array([
        [0.1, 0.2],
        [0.2, 0.1],
        [0.8, 0.9],
        [0.9, 0.8],
        [0.15, 0.25],
        [0.85, 0.95],
    ])

    y = np.array([
        "happy",
        "happy",
        "sad",
        "sad",
        "happy",
        "sad",
    ])

    model = build_models()["logistic_regression"]
    model.fit(X, y)

    metrics, report, matrix = evaluate_model(
        model,
        X,
        y,
        ["happy", "sad"],
    )

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["weighted_f1"] <= 1

    assert matrix.shape == (2, 2)
    assert "happy" in report
    assert "sad" in report
