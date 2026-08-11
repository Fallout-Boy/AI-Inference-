from transformers import pipeline

from app.core.config import settings


class InferenceEngine:
    def __init__(self):
        self._pipeline = None
        self._is_loaded = False
        self._task = "sentiment-analysis"

    def load_model(self) -> None:
        if self._pipeline is None:
            self._pipeline = pipeline(task=self._task, model=settings.model_name)
            self._is_loaded = True

    def predict(self, text: str) -> dict:
        if self._pipeline is None:
            raise RuntimeError("Model is not loaded.")

        return self._pipeline(text)[0]

    def predict_batch(self, texts: list[str]) -> list[dict]:
        if self._pipeline is None:
            raise RuntimeError("Model is not loaded.")

        return self._pipeline(texts)

    def is_ready(self) -> bool:
        return self._is_loaded

    def get_model_info(self) -> dict:
        return {
            "model_name": settings.model_name,
            "task": self._task,
            "ready": self.is_ready(),
        }
