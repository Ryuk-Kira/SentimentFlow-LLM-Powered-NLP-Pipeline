"""Intent classification stage for SentimentFlow."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv


load_dotenv()


INTENTS = {
    "complaint",
    "praise",
    "question",
    "refund_request",
    "technical_issue",
    "general",
}


class IntentClassifier:
    def __init__(self, use_llm: bool | None = None) -> None:
        self.use_llm = (
            os.getenv("OPENAI_API_KEY") is not None
            if use_llm is None
            else use_llm
        )
        self.model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._chain: Any | None = None

    def classify_intent(self, text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty.")

        if self.use_llm:
            llm_result = self._classify_with_langchain(cleaned)
            if llm_result is not None:
                return llm_result

        return self._classify_with_heuristics(cleaned)

    def _classify_with_langchain(self, text: str) -> dict[str, Any] | None:
        try:
            if self._chain is None:
                from langchain_core.output_parsers import StrOutputParser
                from langchain_core.prompts import ChatPromptTemplate
                from langchain_openai import ChatOpenAI

                prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "Classify the user message into exactly one intent: "
                            "complaint, praise, question, refund_request, "
                            "technical_issue, general. Return only the label.",
                        ),
                        ("human", "{text}"),
                    ]
                )
                llm = ChatOpenAI(model=self.model_name, temperature=0)
                self._chain = prompt | llm | StrOutputParser()

            raw_intent = str(self._chain.invoke({"text": text})).strip().lower()
            normalized = raw_intent.replace(" ", "_").replace("-", "_")
            if normalized in INTENTS:
                return {"intent": normalized, "confidence": 0.9, "source": "langchain"}
        except Exception:
            return None

        return None

    def _classify_with_heuristics(self, text: str) -> dict[str, Any]:
        lower = text.lower()

        if any(term in lower for term in ("refund", "return my money", "money back", "chargeback")):
            intent = "refund_request"
            confidence = 0.86
        elif any(term in lower for term in ("not working", "bug", "crash", "error", "broken", "issue", "login")):
            intent = "technical_issue"
            confidence = 0.82
        elif "?" in text or lower.startswith(("what", "why", "how", "when", "where", "can ", "could ", "is ", "are ")):
            intent = "question"
            confidence = 0.78
        elif any(term in lower for term in ("love", "great", "excellent", "amazing", "thanks", "thank you", "awesome")):
            intent = "praise"
            confidence = 0.82
        elif any(term in lower for term in ("bad", "terrible", "hate", "angry", "late", "poor", "worst", "disappointed")):
            intent = "complaint"
            confidence = 0.8
        else:
            intent = "general"
            confidence = 0.6

        return {"intent": intent, "confidence": confidence, "source": "heuristic"}


_default_classifier = IntentClassifier()


def classify_intent(text: str) -> dict[str, Any]:
    return _default_classifier.classify_intent(text)
