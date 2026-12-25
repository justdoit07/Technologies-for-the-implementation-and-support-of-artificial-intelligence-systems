"""Пересчитать NLL и PPL ruGPT-8 на полном тесте, не меняя архивные результаты."""
from pathlib import Path
import math, json, os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
from ml_app.model import PoetryModel

BASE = Path(__file__).resolve().parent


def evaluate(model, poems):
    loss_sum = hits = total = 0
    for poem in poems:
        ids = model.encode(poem["text"] + "\n")
        start, counted = 0, 1
        while counted < len(ids):
            end = min(start + 384, len(ids))
            logits, _ = model.forward(ids[start:end-1], all_tokens=True)
            z = logits[counted-start-1:]
            target = np.array(ids[counted:end])
            hits += int((z.argmax(1) == target).sum())
            z -= z.max(1, keepdims=True)
            nll = np.log(np.exp(z).sum(1, dtype=np.float64)) - z[np.arange(len(z)), target]
            loss_sum += float(nll.sum())
            total += len(target)
            counted, start = end, start + 288
    return dict(works=len(poems), tokens=total, loss=loss_sum / total,
                ppl=math.exp(loss_sum / total), top1=hits / total)


if __name__ == "__main__":
    rows = (BASE / "data/test.jsonl").read_text(encoding="utf-8-sig").splitlines()
    result = evaluate(PoetryModel(BASE / "model"), list(map(json.loads, rows)))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    assert result["tokens"] == 14734 and abs(result["ppl"] - 55.228) < 0.02
