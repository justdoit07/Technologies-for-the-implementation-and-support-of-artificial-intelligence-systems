from pathlib import Path
import json
import joblib
import numpy as np
import bentoml
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

# Разбиение и гиперпараметры из ЛР № 5
ds = load_breast_cancer()
xtr, xte, ytr, yte = train_test_split(
    ds.data, ds.target, test_size=0.2, stratify=ds.target, random_state=42)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                            early_stopping=True, random_state=42))
]).fit(xtr, ytr)

info = dict(task="classification", feature_names=ds.feature_names.tolist(),
            variant="v1", version="1.0.0", classes=pipe.classes_.tolist(),
            target_names=ds.target_names.tolist())
Path("model").mkdir(exist_ok=True)
joblib.dump(dict(pipeline=pipe, **info), "model/model.joblib")
saved = bentoml.sklearn.save_model(
    "churn_mlp", pipe, labels={"task": info["task"], "variant": "v1", "n_features": "30"},
    metadata=info, signatures={"predict": {"batchable": True},
                              "predict_proba": {"batchable": True}})
tag = str(saved.tag)
Path("model/tag.txt").write_text(tag, encoding="utf-8")
yhat = pipe.predict(xte)
proba = pipe.predict_proba(xte)
reloaded = bentoml.sklearn.load_model(tag)
np.testing.assert_allclose(reloaded.predict_proba(xte), proba, atol=1e-12, rtol=0)
metrics = dict(train=len(xtr), test=len(xte), n_features=xte.shape[1],
               iterations=pipe["model"].n_iter_, correct=int((yte == yhat).sum()),
               accuracy=accuracy_score(yte, yhat), auc=roc_auc_score(yte, proba[:, 1]),
               matrix=confusion_matrix(yte, yhat).tolist())
Path("evidence").mkdir(exist_ok=True)
Path("evidence/model.json").write_text(json.dumps(metrics, indent=2))
Path("test.json").write_text(json.dumps(dict(x=xte.tolist(), y=yte.tolist(),
                                             pred=yhat.tolist(), proba=proba.tolist())))
print("Model Store:", tag)
print(f"Обучение: {len(xtr)}, тест: {len(xte)}, признаков: {xte.shape[1]}")
print(f"Итераций: {metrics['iterations']}, верно: {metrics['correct']}/{len(yte)}, "
      f"accuracy = {metrics['accuracy']:.4%}, ROC AUC = {metrics['auc']:.6f}")
print("Матрица ошибок (строки — истинный класс):", metrics["matrix"])
print("Вероятности после чтения из Model Store совпали на всех объектах.")
