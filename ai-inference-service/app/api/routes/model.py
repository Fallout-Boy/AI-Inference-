from fastapi import APIRouter, Depends

from app.dependencies import get_engine
from app.engine.inference_engine import InferenceEngine
from app.schemas.prediction import ModelInfoResponse


router = APIRouter(prefix="/model", tags=["Model"])


@router.get("/info", response_model=ModelInfoResponse)
async def model_info(engine: InferenceEngine = Depends(get_engine)):
    return engine.get_model_info()
