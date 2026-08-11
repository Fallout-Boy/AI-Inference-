# AI Inference Service

A REST API for text sentiment analysis built with FastAPI and Hugging Face Transformers.

## Features

- Sentiment analysis using a pretrained Hugging Face model
- Single prediction endpoint
- Batch prediction endpoint
- Health check endpoint
- Model information endpoint
- Pydantic request/response validation
- Docker & Docker Compose support
- Unit tests with pytest

## Tech Stack

- Python 3.12
- FastAPI
- Transformers (Hugging Face)
- PyTorch
- Pydantic v2
- Docker
- Pytest

## Project Structure

```text
app/
├── api/
├── core/
├── engine/
├── schemas/
├── services/
└── main.py

tests/

Dockerfile
docker-compose.yml
requirements.txt
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd ai-inference-service
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the application

Using Docker:

```bash
docker compose up --build
```

or locally:

```bash
uvicorn app.main:app --reload
```

Swagger UI:

```
http://localhost:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Predict sentiment for a single text |
| POST | `/predict/batch` | Predict sentiment for multiple texts |
| GET | `/health` | Check service health |
| GET | `/model/info` | Get model information |

## Running tests

```bash
python -m pytest -v
```

Example:

```text
====== 6 passed ======
```

## Configuration

Application settings are stored in the `.env` file.

Example:

```env
APP_NAME=AI Inference Service
APP_VERSION=1.0.0

MODEL_NAME=distilbert-base-uncased-finetuned-sst-2-english

HOST=0.0.0.0
PORT=8000
```

## Architecture

```
Client
   │
   ▼
FastAPI Router
   │
   ▼
Classifier Service
   │
   ▼
Inference Engine
   │
   ▼
Hugging Face Pipeline
```

## Future Improvements

- Logging
- Custom exception handlers
- Additional unit tests
- CI/CD pipeline
- Model caching