from app.engine.inference_engine import InferenceEngine
from app.schemas.prediction import PredictionRequest, PredictionResponse, BatchPredictionRequest


class ClassifierService:
    def __init__(self, engine: InferenceEngine):
        self._engine = engine

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        result = self._engine.predict(request.text)

        return PredictionResponse(label=result["label"], score=result["score"])

    def predict_batch(self, request: BatchPredictionRequest) -> list[PredictionResponse]:
        results = self._engine.predict_batch(request.texts)

        return [PredictionResponse(label=result["label"], score=result["score"]) for result in results]
