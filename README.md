# SentimentFlow

SentimentFlow is a modular Python 3.11 NLP project that combines a fine-tuned Hugging Face sentiment classifier with LangChain-powered intent classification, entity extraction, and response generation. It exposes the workflow through a FastAPI backend for real-time inference.

## Features

- Fine-tunes DistilBERT with PyTorch and Hugging Face Trainer.
- Saves the model to `models/sentiment_model` for runtime inference.
- Uses LangChain and `langchain-openai` when `OPENAI_API_KEY` is available.
- Falls back to deterministic local heuristics when no trained model or OpenAI key is configured.
- Provides `/health`, `/predict`, and `/pipeline` API endpoints.
- Includes tests, Docker support, and a sample CSV dataset.

## Project Structure

```text
app/
  api/main.py
  core/entity_extractor.py
  core/intent_classifier.py
  core/response_generator.py
  core/sentiment_model.py
  pipeline/sentimentflow.py
  training/train.py
data/sample_sentiment.csv
tests/test_api.py
frontend/streamlit_app.py
Dockerfile
requirements.txt
```

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Optional `.env` values:

```bash
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-4o-mini
SENTIMENT_MODEL_DIR=models/sentiment_model
```

If `OPENAI_API_KEY` is not set, intent classification, entity extraction, and response generation use local heuristic fallbacks.

## Dataset Format

The sentiment training CSV must contain `text` and `label` columns:

```csv
text,label
"I love this product",positive
"This is terrible",negative
"It is okay",neutral
```

The included sample dataset is at `data/sample_sentiment.csv`.

## Train the Sentiment Model

DistilBERT is the default because it trains faster locally:

```bash
python -m app.training.train \
  --data-path data/sample_sentiment.csv \
  --model-name distilbert-base-uncased \
  --output-dir models/sentiment_model
```

To switch to BERT:

```bash
python -m app.training.train \
  --data-path data/sample_sentiment.csv \
  --model-name bert-base-uncased \
  --output-dir models/sentiment_model
```

For a portfolio demo, use the sample data as a smoke test, then train with a larger balanced dataset before showing metrics.

## Run the API

```bash
uvicorn app.api.main:app --reload
```

Open the interactive docs at:

```text
http://127.0.0.1:8000/docs
```

## Run the Streamlit Frontend

Start the FastAPI backend first:

```bash
uvicorn app.api.main:app --reload
```

In another terminal, start Streamlit:

```bash
streamlit run frontend/streamlit_app.py
```

By default, the frontend calls:

```text
http://127.0.0.1:8000/pipeline
```

To point it at a different API server:

```bash
SENTIMENTFLOW_API_URL=http://127.0.0.1:8000 streamlit run frontend/streamlit_app.py
```

## API Examples

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Sentiment only:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"I love this product"}'
```

Full pipeline:

```bash
curl -X POST http://127.0.0.1:8000/pipeline \
  -H "Content-Type: application/json" \
  -d '{"text":"My Samsung phone is broken. Can I get a refund for order ABC123?"}'
```

## Run Tests

```bash
pytest
```

## Docker

Build the image from the project root:

```bash
docker build -t sentimentflow .
```

Run the API without an OpenAI key. If no trained model is mounted, the API still starts and uses the local sentiment fallback:

```bash
docker run --rm --name sentimentflow-api -p 8000:8000 sentimentflow
```

Run with environment variables from `.env`:

```bash
docker run --rm --name sentimentflow-api -p 8000:8000 --env-file .env sentimentflow
```

Run with a trained model from `models/sentiment_model` mounted into the container:

```bash
docker run --rm --name sentimentflow-api \
  -p 8000:8000 \
  -v "$(pwd)/models:/app/models:ro" \
  sentimentflow
```

Run with both `.env` and a mounted trained model:

```bash
docker run --rm --name sentimentflow-api \
  -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/models:/app/models:ro" \
  sentimentflow
```

Verify the running container:

```bash
curl http://127.0.0.1:8000/health
```

Run tests inside the image:

```bash
docker run --rm sentimentflow pytest
```

Stop a named container if it is running in detached mode:

```bash
docker stop sentimentflow-api
```

## Portfolio Explanation

SentimentFlow demonstrates an end-to-end production-style NLP architecture:

- `app/training/train.py` covers supervised fine-tuning, evaluation, and model persistence.
- `app/core` keeps each NLP capability reusable and independently testable.
- `app/pipeline/sentimentflow.py` composes sentiment, intent, entities, and response generation into one workflow.
- `app/api/main.py` turns the pipeline into a real-time API with typed request and response models.
- Docker and tests show that the project can be packaged, validated, and deployed.
