from fastapi import APIRouter

from fastapi import Depends

from app.dependencies import get_engine
from app.engine.inference_engine import InferenceEngine


router = APIRouter(prefix="/health", tags=["Health"])


@router.get("")
async def health(engine: InferenceEngine = Depends(get_engine)):
    return {
        "status": "ok",
        "model_loaded": engine.is_ready(),
    }
