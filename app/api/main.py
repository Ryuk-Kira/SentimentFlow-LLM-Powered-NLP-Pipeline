"""FastAPI application for SentimentFlow."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.core.sentiment_model import SentimentModel
from app.pipeline.sentimentflow import SentimentFlow


app = FastAPI(
    title="SentimentFlow",
    description="LLM-powered NLP pipeline for sentiment, intent, entities, and response generation.",
    version="1.0.0",
)

sentiment_model = SentimentModel()
pipeline = SentimentFlow(sentiment_model=sentiment_model)


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to analyze.")


class HealthResponse(BaseModel):
    status: str
    service: str


class SentimentResponse(BaseModel):
    text: str
    label: str
    score: float
    source: str


class IntentResponse(BaseModel):
    intent: str
    confidence: float
    source: str


class PipelineResponse(BaseModel):
    text: str
    sentiment: dict[str, Any]
    intent: IntentResponse
    entities: dict[str, list[str]]
    response: str
    metadata: dict[str, str]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="SentimentFlow")


@app.post("/predict", response_model=SentimentResponse)
def predict(request: TextRequest) -> SentimentResponse:
    text = _clean_text(request.text)
    try:
        result = sentiment_model.predict_sentiment(text)
        return SentimentResponse(text=text, **result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Sentiment prediction failed.") from exc


@app.post("/pipeline", response_model=PipelineResponse)
def run_pipeline(request: TextRequest) -> PipelineResponse:
    text = _clean_text(request.text)
    try:
        result = pipeline.run_pipeline(text)
        return PipelineResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Pipeline execution failed.") from exc


def _clean_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    return cleaned
