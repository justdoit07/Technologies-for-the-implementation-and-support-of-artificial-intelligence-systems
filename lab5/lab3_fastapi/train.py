"""Воспроизводимое обучение варианта v1 без загрузок из сети."""
import json
from pathlib import Path
import platform
import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parent


def train():
    ds = load_breast_cancer()
    xtr, xte, ytr, yte = train_test_split(ds.data, ds.target, test_size=0.2,
                                        stratify=ds.target, random_state=42)
    pipe = Pipeline([('scaler', StandardScaler()),
                     ('model', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                                             early_stopping=True, random_state=42))])
    pipe.fit(xtr, ytr)
    bundle = dict(pipeline=pipe, task='classification', feature_names=ds.feature_names.tolist(),
                  variant='v1', version='1.0.0', classes=pipe.classes_.tolist(),
                  target_names=ds.target_names.tolist())
    (ROOT / 'model').mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / 'model/model.joblib')
    metrics = dict(dataset='Breast Cancer Wisconsin (Diagnostic)', variant='v1', seed=42,
                   train_size=len(xtr), test_size=len(xte), n_features=xtr.shape[1],
                   accuracy=float(accuracy_score(yte, pipe.predict(xte))),
                   roc_auc=float(roc_auc_score(yte, pipe.predict_proba(xte)[:, 1])),
                   confusion_matrix=confusion_matrix(yte, pipe.predict(xte)).tolist(),
                   iterations=pipe['model'].n_iter_, python=platform.python_version(),
                   sklearn=sklearn.__version__, numpy=np.__version__)
    (ROOT / 'model/metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    samples = dict(single={'features': xte[0].tolist()}, batch={'instances': xte[:2].tolist()},
                   expected_classes=yte[:2].tolist())
    (ROOT / 'examples').mkdir(exist_ok=True)
    for key in ('single', 'batch'):
        (ROOT / f'examples/{key}.json').write_text(json.dumps(samples[key], indent=2), encoding='utf-8')
    (ROOT / 'examples/bad.json').write_text('{"features": [1.0]}', encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


if __name__ == '__main__':
    train()
