import numpy as np
import bentoml
from bentoml.models import BentoModel
from bentoml.exceptions import InvalidArgument
from starlette.applications import Starlette
from starlette.responses import RedirectResponse
from starlette.routing import Route

TAG = "churn_mlp:iythsuh7okhxparc"

async def docs(request):
    return RedirectResponse("/")

# В этой версии BentoML встроенный Swagger UI открыт по адресу /.
aliases = Starlette(routes=[Route("/docs", docs)])

@bentoml.service(workers=1, resources={"cpu": "1"}, traffic={"timeout": 30})
@bentoml.asgi_app(aliases, path="/")
class MLPService:
    """Классификация Breast Cancer Wisconsin по 30 признакам. Вариант V1."""
    ref = BentoModel(TAG)

    def __init__(self):
        self.model = bentoml.sklearn.load_model(TAG)
        self.sizes = []

    @bentoml.api(batchable=True, batch_dim=0, max_batch_size=64, max_latency_ms=500)
    def predict(self, features: list[list[float]]) -> list[dict]:
        """Одна строка содержит 30 признаков. Порядок ответов совпадает с входным."""
        if not features or any(len(row) != 30 for row in features):
            raise InvalidArgument("Expected 30 features per row")
        x = np.asarray(features, dtype=float)
        if not np.isfinite(x).all():
            raise InvalidArgument("Expected finite values")
        prob = self.model.predict_proba(x)  # один вызов на весь пакет
        self.sizes.append(len(x))
        print(f"MLP batch_size={len(x)}", flush=True)
        return [{"class_id": int(self.model.classes_[p.argmax()]),
                 "proba": p.tolist()} for p in prob]

    @bentoml.api
    def metadata(self) -> dict:
        return {"task": "classification", "model": TAG, "variant": "v1",
                "n_features": int(self.model.n_features_in_), "classes": [0, 1]}

    @bentoml.api
    def batches(self) -> list[int]:
        """Размеры пакетов с начала учебного запуска."""
        return list(self.sizes)
