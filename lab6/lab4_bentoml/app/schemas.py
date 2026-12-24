from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field

FiniteNumber = Annotated[float, Field(allow_inf_nan=False)]
Vector = Annotated[list[FiniteNumber], Field(min_length=1)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    features: Vector = Field(description='30 признаков в порядке /metadata.feature_names')


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    instances: list[Vector] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    model_version: str
    task: Literal['classification', 'regression']
    class_id: int | None = None
    proba: list[float] | None = None
    prediction: float | None = None


class BatchResponse(BaseModel):
    model_version: str
    task: str
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str = 'ok'
    model_version: str
