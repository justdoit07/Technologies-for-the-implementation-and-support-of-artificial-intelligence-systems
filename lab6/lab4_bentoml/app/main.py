import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from app import schemas
from app.model import ModelService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('ml-api')
API_VERSION = '1.0.0'


@asynccontextmanager
async def lifespan(app):
    app.state.service = ModelService()
    logger.info('Model loaded: %s version=%s', app.state.service.path, app.state.service.version)
    yield
    app.state.service = None


app = FastAPI(title='MLP Serving API — Laboratory 5', version=API_VERSION, lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Не возвращаем NaN/Infinity и объекты исключений в JSON ошибки.
    errors = [{k: v for k, v in e.items() if k not in ('input', 'ctx')} for e in exc.errors()]
    return JSONResponse(status_code=422, content={'detail': jsonable_encoder(errors)})


def service(request):
    svc = getattr(request.app.state, 'service', None)
    if svc is None:
        raise HTTPException(503, 'model not loaded')
    return svc


@app.get('/health', response_model=schemas.HealthResponse)
def health(request: Request):
    svc = getattr(request.app.state, 'service', None)
    return {'status': 'ok', 'model_version': svc.version if svc else 'unavailable'}


@app.get('/ready')
def ready(request: Request):
    svc = service(request)
    return {'ready': True, 'model_version': svc.version}


@app.get('/metadata')
def metadata(request: Request):
    return service(request).metadata()


@app.post('/predict', response_model=schemas.PredictResponse, response_model_exclude_none=True)
def predict(payload: schemas.PredictRequest, request: Request):
    svc = service(request)
    try:
        result = svc.predict_one(payload.features)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return dict(model_version=svc.version, task=svc.task, **result)


@app.post('/predict/batch', response_model=schemas.BatchResponse, response_model_exclude_none=True)
def batch(payload: schemas.BatchRequest, request: Request):
    svc = service(request)
    try:
        values = svc.predict_batch(payload.instances)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return dict(model_version=svc.version, task=svc.task,
                results=[dict(model_version=svc.version, task=svc.task, **v) for v in values])
