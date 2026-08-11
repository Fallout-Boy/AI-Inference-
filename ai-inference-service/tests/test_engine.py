from app.engine.inference_engine import InferenceEngine


def test_is_ready():
    engine = InferenceEngine()

    engine._is_loaded = False
    assert engine.is_ready() is False

    engine._is_loaded = True
    assert engine.is_ready() is True


def test_get_model_info():
    engine = InferenceEngine()

    engine._is_loaded = True

    info = engine.get_model_info()

    assert info["ready"] is True
