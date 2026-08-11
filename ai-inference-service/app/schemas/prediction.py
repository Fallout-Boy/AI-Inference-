from pydantic import BaseModel, Field
from typing import Annotated
from app.core.config import settings


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.max_text_length)


class PredictionResponse(BaseModel):
    label: str
    score: float


class BatchPredictionRequest(BaseModel):
    texts: list[Annotated[str, Field(min_length=1, max_length=settings.max_text_length)]] = Field(
        ..., min_length=1, max_length=settings.max_batch_size
    )


class ModelInfoResponse(BaseModel):
    model_name: str
    task: str
    ready: bool
