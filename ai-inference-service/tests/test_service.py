from unittest.mock import Mock

from app.schemas.prediction import PredictionRequest, BatchPredictionRequest
from app.services.classifier_service import ClassifierService


def test_predict():
    mock_engine = Mock()
    mock_engine.predict.return_value = {"label": "POSITIVE", "score": 0.99}

    service = ClassifierService(mock_engine)

    request = PredictionRequest(text="I love Python")

    response = service.predict(request)

    assert response.label == "POSITIVE"
    assert response.score == 0.99

    mock_engine.predict.assert_called_once_with("I love Python")


def test_predict_batch():
    mock_engine = Mock()
    mock_engine.predict_batch.return_value = [
        {"label": "POSITIVE", "score": 0.99},
        {"label": "NEGATIVE", "score": 0.95},
    ]

    service = ClassifierService(mock_engine)
    request = BatchPredictionRequest(texts=["Good", "Bad"])
    response = service.predict_batch(request)

    assert len(response) == 2
    assert response[0].label == "POSITIVE"
    assert response[1].label == "NEGATIVE"

    mock_engine.predict_batch.assert_called_once_with(["Good", "Bad"])
