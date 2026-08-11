from app.engine.inference_engine import InferenceEngine
from app.services.classifier_service import ClassifierService


engine = InferenceEngine()


def get_engine() -> InferenceEngine:
    return engine


def get_classifier_service() -> ClassifierService:
    return ClassifierService(engine)
