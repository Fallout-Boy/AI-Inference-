from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.dependencies import engine

from app.api.routes.prediction import router as prediction_router
from app.api.routes.health import router as health_router
from app.api.routes.model import router as model_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading AI model...")
    engine.load_model()
    print("AI model loaded successfully.")

    yield

    print("Stopping application...")


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)

app.include_router(prediction_router)
app.include_router(model_router)
app.include_router(health_router)
