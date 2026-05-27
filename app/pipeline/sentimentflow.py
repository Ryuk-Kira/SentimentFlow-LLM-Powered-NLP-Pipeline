"""End-to-end NLP workflow for SentimentFlow."""

from __future__ import annotations

from typing import Any

from app.core.entity_extractor import EntityExtractor
from app.core.intent_classifier import IntentClassifier
from app.core.response_generator import ResponseGenerator
from app.core.sentiment_model import SentimentModel


class SentimentFlow:
    def __init__(
        self,
        sentiment_model: SentimentModel | None = None,
        intent_classifier: IntentClassifier | None = None,
        entity_extractor: EntityExtractor | None = None,
        response_generator: ResponseGenerator | None = None,
    ) -> None:
        self.sentiment_model = sentiment_model or SentimentModel()
        self.intent_classifier = intent_classifier or IntentClassifier()
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.response_generator = response_generator or ResponseGenerator()

    def run_pipeline(self, text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty.")

        sentiment = self.sentiment_model.predict_sentiment(cleaned)
        intent = self.intent_classifier.classify_intent(cleaned)
        entities = self.entity_extractor.extract_entities(cleaned)
        response = self.response_generator.generate_response(
            cleaned,
            sentiment=sentiment,
            intent=intent,
            entities=entities,
        )

        return {
            "text": cleaned,
            "sentiment": sentiment,
            "intent": intent,
            "entities": entities,
            "response": response["response"],
            "metadata": {
                "sentiment_source": sentiment.get("source", "unknown"),
                "intent_source": intent.get("source", "unknown"),
                "response_source": response.get("source", "unknown"),
            },
        }


_default_pipeline = SentimentFlow()


def run_pipeline(text: str) -> dict[str, Any]:
    return _default_pipeline.run_pipeline(text)
