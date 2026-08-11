import pytest
from unittest.mock import Mock
from fastapi.testclient import TestClient

from app.dependencies import engine, get_engine, get_classifier_service
from app.main import app
from app.schemas.prediction import PredictionResponse


client = TestClient(app)

mock_engine = Mock()
mock_service = Mock()

engine.load_model = Mock()


@pytest.fixture(autouse=True)
def setup_overrides():
    app.dependency_overrides[get_engine] = lambda: mock_engine
    app.dependency_overrides[get_classifier_service] = lambda: mock_service
    yield
    app.dependency_overrides.clear()


def test_health():
    mock_engine.is_ready.return_value = True
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info():
    mock_engine.get_model_info.return_value = {
        "model_name": "test-model",
        "task": "sentiment-analysis",
        "ready": True,
    }
    response = client.get("/model/info")

    assert response.status_code == 200
    assert response.json() == {
        "model_name": "test-model",
        "task": "sentiment-analysis",
        "ready": True,
    }


def test_predict():
    mock_service.predict.return_value = PredictionResponse(label="POSITIVE", score=0.95)
    response = client.post("/predict", json={"text": "I love coding"})

    assert response.status_code == 200
    assert response.json() == {"label": "POSITIVE", "score": 0.95}
    mock_service.predict.assert_called_once()


def test_predict_batch():
    mock_service.predict_batch.return_value = [
        PredictionResponse(label="POSITIVE", score=0.95),
        PredictionResponse(label="NEGATIVE", score=0.90),
    ]
    response = client.post("/predict/batch", json={"texts": ["Good", "Bad"]})

    assert response.status_code == 200
    assert response.json() == [
        {"label": "POSITIVE", "score": 0.95},
        {"label": "NEGATIVE", "score": 0.90},
    ]
    mock_service.predict_batch.assert_called_once()


def test_predict_validation_error():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_predict_batch_validation_error_empty_list():
    response = client.post("/predict/batch", json={"texts": []})
    assert response.status_code == 422


def test_predict_batch_validation_error_empty_item():
    response = client.post("/predict/batch", json={"texts": ["Valid", ""]})
    assert response.status_code == 422


def test_predict_service_error():
    mock_service.predict.side_effect = RuntimeError("Model is not loaded.")
    response = client.post("/predict", json={"text": "Hello"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not loaded."
