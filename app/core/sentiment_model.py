"""Runtime sentiment inference for SentimentFlow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


load_dotenv()


DEFAULT_MODEL_DIR = Path(os.getenv("SENTIMENT_MODEL_DIR", "models/sentiment_model"))

POSITIVE_TERMS = {
    "amazing",
    "awesome",
    "best",
    "excellent",
    "good",
    "great",
    "happy",
    "love",
    "loved",
    "perfect",
    "satisfied",
    "thanks",
    "wonderful",
}

NEGATIVE_TERMS = {
    "angry",
    "awful",
    "bad",
    "broken",
    "crash",
    "crashed",
    "defective",
    "disappointed",
    "hate",
    "horrible",
    "late",
    "poor",
    "refund",
    "terrible",
    "worst",
}


@dataclass(frozen=True)
class SentimentResult:
    label: str
    score: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "score": self.score, "source": self.source}


class SentimentModel:
    """Load a saved Hugging Face classifier and expose a small prediction API."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._load_error: str | None = None

    def _load_model(self) -> bool:
        if self._model is not None and self._tokenizer is not None and self._torch is not None:
            return True

        if not self.model_dir.exists():
            self._load_error = f"Model directory does not exist: {self.model_dir}"
            return False

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self._model.eval()
            return True
        except Exception as exc:  # pragma: no cover - depends on local ML environment
            self._load_error = str(exc)
            self._tokenizer = None
            self._model = None
            self._torch = None
            return False

    def predict_sentiment(self, text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty.")

        if self._load_model():
            return self._predict_with_model(cleaned).to_dict()

        return self._predict_with_heuristics(cleaned).to_dict()

    def _predict_with_model(self, text: str) -> SentimentResult:
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._torch is not None

        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with self._torch.no_grad():
            outputs = self._model(**inputs)
            probabilities = self._torch.nn.functional.softmax(outputs.logits, dim=-1)
            score_tensor, predicted_id_tensor = self._torch.max(probabilities, dim=-1)

        predicted_id = int(predicted_id_tensor.item())
        score = float(score_tensor.item())
        id2label = getattr(self._model.config, "id2label", {})
        label = id2label.get(predicted_id, str(predicted_id))
        return SentimentResult(label=label.lower(), score=round(score, 4), source="model")

    def _predict_with_heuristics(self, text: str) -> SentimentResult:
        tokens = {token.strip(".,!?;:()[]{}\"'").lower() for token in text.split()}
        positive_hits = len(tokens & POSITIVE_TERMS)
        negative_hits = len(tokens & NEGATIVE_TERMS)

        if positive_hits > negative_hits:
            label = "positive"
            score = min(0.95, 0.65 + positive_hits * 0.1)
        elif negative_hits > positive_hits:
            label = "negative"
            score = min(0.95, 0.65 + negative_hits * 0.1)
        else:
            label = "neutral"
            score = 0.55

        return SentimentResult(label=label, score=round(score, 4), source="heuristic")


_default_model = SentimentModel()


def predict_sentiment(text: str) -> dict[str, Any]:
    return _default_model.predict_sentiment(text)
