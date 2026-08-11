from fastapi import APIRouter, Depends, HTTPException

from app.schemas.prediction import PredictionRequest, PredictionResponse, BatchPredictionRequest
from app.services.classifier_service import ClassifierService
from app.dependencies import get_classifier_service


router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post("", response_model=PredictionResponse)
async def predict(request: PredictionRequest, service: ClassifierService = Depends(get_classifier_service)):
    try:
        return service.predict(request)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/batch", response_model=list[PredictionResponse])
async def predict_batch(request: BatchPredictionRequest, service: ClassifierService = Depends(get_classifier_service)):
    try:
        return service.predict_batch(request)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
