from pathlib import Path
import io
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile

base = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1] / "model"))
meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
session = ort.InferenceSession(str(base / "resnet.onnx"),
                               providers=["CPUExecutionProvider"])
app = FastAPI(title="MNIST · ResNet18", version="1.0.0",
              description="Распознавание рукописных цифр. Светлая цифра на тёмном фоне.")


@app.get("/health", summary="Состояние сервиса")
def health():
    return {"status": "ok", "variant": meta["variant"], "runtime": "onnxruntime"}


@app.get("/metadata", summary="Параметры модели")
def metadata():
    return meta


@app.post("/predict", summary="Распознать цифру")
def predict(file: UploadFile = File(...)):
    data = file.file.read(5_000_001)
    if len(data) > 5_000_000:
        raise HTTPException(413, "Файл больше 5 МБ")
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.width * original.height > 16_000_000:
                raise HTTPException(413, "Слишком большое разрешение")
            size = meta["input_size"]
            img = ImageOps.exif_transpose(original).convert("L")
            img = img.resize((size, size), Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "Не удалось прочитать изображение")

    x = np.asarray(img, dtype=np.float32) / np.float32(255)
    x = (x - np.float32(meta["mean"])) / np.float32(meta["std"])
    z = session.run(["logits"], {"input": x[None, None, :, :]})[0][0]
    exp = np.exp(z.astype(np.float64) - z.max())
    proba = exp / exp.sum()
    k = int(proba.argmax())
    return {"class_id": k, "class_name": meta["class_names"][k],
            "proba": [round(float(p), 8) for p in proba]}
