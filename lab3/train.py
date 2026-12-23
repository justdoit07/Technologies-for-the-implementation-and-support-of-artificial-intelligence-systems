"""Обучение MLP (вариант V1, Breast Cancer) и сохранение model/model.joblib."""
import json
import os

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VARIANT = "v1"
SEED = 42


def load_data(variant: str):
    if variant == "v1":
        ds = load_breast_cancer()
        feature_names = [str(name) for name in ds.feature_names]
        return ds.data, ds.target, "classification", feature_names, "malignant"
    raise ValueError(f"Неизвестный вариант: {variant}")


def build_model(task: str):
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=400,
        early_stopping=True,
        random_state=SEED,
    )


def main():
    X, y, task, feature_names, target_name = load_data(VARIANT)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y if task == "classification" else None,
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", build_model(task)),
    ]).fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 4),
    }
    if proba.shape[1] == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_test, proba[:, 1])), 4)

    os.makedirs("model", exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "task": task,
        "feature_names": feature_names,
        "target_name": target_name,
        "variant": VARIANT,
        "metrics": metrics,
        "class_names": ["malignant", "benign"],
    }
    joblib.dump(bundle, "model/model.joblib")
    with open("model/metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {k: v for k, v in bundle.items() if k != "pipeline"},
            f,
            ensure_ascii=False,
            indent=2,
        )

    os.makedirs("logs", exist_ok=True)
    examples = []
    for i in range(5):
        values = [round(float(v), 4) for v in X_test[i]]
        examples.append({"index": i, "y_true": int(y_test[i]), "values": values})
    with open("logs/examples.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)

    print("Вариант:", VARIANT, "| задача:", task)
    print("Обучающая выборка:", len(y_train), "| тестовая:", len(y_test))
    print("Признаков:", len(feature_names))
    print("Метрики:", json.dumps(metrics, ensure_ascii=False))
    print("Сохранено: model/model.joblib, model/metadata.json, logs/examples.json")
    print("\nПример входа (первая строка теста):")
    print(*examples[0]["values"])


if __name__ == "__main__":
    main()
