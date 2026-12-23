import os
import sys
import json
import time
import joblib
import numpy as np

MODEL_PATH = os.environ.get("MODEL_PATH", "model/model.joblib")
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
task = bundle["task"]
feature_names = bundle["feature_names"]


def predict(values):
    x = np.asarray(values, dtype=float).reshape(1, -1)
    if task == "classification":
        proba = pipeline.predict_proba(x)[0]
        return {
            "task": "classification",
            "class_id": int(proba.argmax()),
            "proba": proba.round(4).tolist(),
        }
    value = float(pipeline.predict(x)[0])
    return {"task": "regression", "prediction": round(value, 4)}


if __name__ == "__main__":
    values = [float(v) for v in sys.argv[1:]]
    if len(values) != len(feature_names):
        raise SystemExit(
            f"Ожидается {len(feature_names)} значений, получено {len(values)}"
        )
    started = time.perf_counter()
    result = predict(values)
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(json.dumps(result, ensure_ascii=False))
    print(f"inference_ms={elapsed_ms:.3f}", file=sys.stderr)
