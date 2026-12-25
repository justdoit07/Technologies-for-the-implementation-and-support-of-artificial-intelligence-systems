"""REST API, веб-страница и метрики. Один рабочий процесс на контейнер."""
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import (CollectorRegistry, Counter, Gauge, Histogram,
                               generate_latest, CONTENT_TYPE_LATEST)
from .model import PoetryModel

HERE = Path(__file__).resolve().parent
reg = CollectorRegistry()
requests = Counter("poetry_requests", "POST /generate by response group",
                   ["status"], registry=reg)
for label in ("2xx", "4xx", "5xx"):
    requests.labels(label)
duration = Histogram("poetry_duration_seconds", "Successful generation latency",
                     buckets=(.1,.25,.5,.75,1,1.5,2,2.5,3,4,5,6,8,10,15,20,30,60,120), registry=reg)
tokens = Counter("poetry_tokens", "Sampled tokens", registry=reg)
active = Gauge("poetry_active", "Active inferences", registry=reg)
gate = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.model = PoetryModel(HERE.parent / "model")
    yield
    app.state.model = None


app = FastAPI(title="Продолжение стихотворения", version="1.0", lifespan=lifespan)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    prompt: str = Field(min_length=1, max_length=240, examples=["Над тихой рекой"])
    lines: int = Field(default=4, ge=1, le=6)
    temperature: float = Field(default=0.8, ge=0.2, le=1.2)
    seed: int = Field(default=18, ge=0, le=2_147_483_647)


@app.middleware("http")
async def observe(request, call_next):
    if request.url.path != "/generate" or request.method != "POST":
        return await call_next(request)
    start, status = perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        requests.labels(f"{status // 100}xx").inc()
        if 200 <= status < 300:
            duration.observe(perf_counter() - start)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health():
    if getattr(app.state, "model", None) is None:
        raise HTTPException(503, "Модель не загружена")
    return {"status": "ok", "model": "ruGPT-8", "parameters": 96880128}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(reg), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.post("/generate")
def generate(query: Query):
    if not gate.acquire(blocking=False):
        raise HTTPException(429, "Модель занята. Повторите запрос через несколько секунд.")
    try:
        with active.track_inprogress():
            result = app.state.model.generate(**query.model_dump())
        tokens.inc(result["tokens"])
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        gate.release()
