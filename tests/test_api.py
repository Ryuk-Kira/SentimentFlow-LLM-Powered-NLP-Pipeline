from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api import main


class StubSentimentModel:
    def predict_sentiment(self, text: str) -> dict[str, Any]:
        return {"label": "positive", "score": 0.91, "source": "test"}


class StubPipeline:
    def run_pipeline(self, text: str) -> dict[str, Any]:
        return {
            "text": text,
            "sentiment": {"label": "negative", "score": 0.88, "source": "test"},
            "intent": {"intent": "refund_request", "confidence": 0.93, "source": "test"},
            "entities": {
                "product": ["product"],
                "issue": ["broken", "late", "refund"],
                "brand": [],
                "person": [],
                "location": [],
                "date": [],
                "order_id": [],
            },
            "response": "I can help review the refund request.",
            "metadata": {
                "sentiment_source": "test",
                "intent_source": "test",
                "response_source": "test",
            },
        }


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "SentimentFlow"}


def test_predict_returns_sentiment(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "sentiment_model", StubSentimentModel())

    response = client.post("/predict", json={"text": "I love this product"})

    assert response.status_code == 200
    assert response.json() == {
        "text": "I love this product",
        "label": "positive",
        "score": 0.91,
        "source": "test",
    }


def test_pipeline_returns_all_stages(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "pipeline", StubPipeline())

    response = client.post(
        "/pipeline",
        json={"text": "My order arrived late and the product is broken. I want a refund."},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "My order arrived late and the product is broken. I want a refund."
    assert body["sentiment"] == {"label": "negative", "score": 0.88, "source": "test"}
    assert body["intent"] == {
        "intent": "refund_request",
        "confidence": 0.93,
        "source": "test",
    }
    assert body["entities"]["issue"] == ["broken", "late", "refund"]
    assert body["response"] == "I can help review the refund request."
    assert body["metadata"] == {
        "sentiment_source": "test",
        "intent_source": "test",
        "response_source": "test",
    }


def test_blank_text_returns_400(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 400
