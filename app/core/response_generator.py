"""Response generation stage for SentimentFlow."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv


load_dotenv()


class ResponseGenerator:
    def __init__(self, use_llm: bool | None = None) -> None:
        self.use_llm = (
            os.getenv("OPENAI_API_KEY") is not None
            if use_llm is None
            else use_llm
        )
        self.model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._chain: Any | None = None

    def generate_response(
        self,
        text: str,
        sentiment: dict[str, Any],
        intent: dict[str, Any],
        entities: dict[str, list[str]],
    ) -> dict[str, str]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty.")

        if self.use_llm:
            llm_result = self._generate_with_langchain(cleaned, sentiment, intent, entities)
            if llm_result is not None:
                return llm_result

        return self._generate_with_template(sentiment, intent, entities)

    def _generate_with_langchain(
        self,
        text: str,
        sentiment: dict[str, Any],
        intent: dict[str, Any],
        entities: dict[str, list[str]],
    ) -> dict[str, str] | None:
        try:
            if self._chain is None:
                from langchain_core.output_parsers import StrOutputParser
                from langchain_core.prompts import ChatPromptTemplate
                from langchain_openai import ChatOpenAI

                prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "Generate one concise, helpful support response. "
                            "Use the sentiment, intent, and entities. Avoid making promises.",
                        ),
                        (
                            "human",
                            "Message: {text}\nSentiment: {sentiment}\n"
                            "Intent: {intent}\nEntities: {entities}",
                        ),
                    ]
                )
                llm = ChatOpenAI(model=self.model_name, temperature=0.2)
                self._chain = prompt | llm | StrOutputParser()

            response = str(
                self._chain.invoke(
                    {
                        "text": text,
                        "sentiment": sentiment,
                        "intent": intent,
                        "entities": entities,
                    }
                )
            ).strip()
            if response:
                return {"response": response, "source": "langchain"}
        except Exception:
            return None

        return None

    def _generate_with_template(
        self,
        sentiment: dict[str, Any],
        intent: dict[str, Any],
        entities: dict[str, list[str]],
    ) -> dict[str, str]:
        label = str(sentiment.get("label", "neutral")).lower()
        intent_label = str(intent.get("intent", "general")).lower()
        product = _first_entity(entities, "product") or "this"
        order_id = _first_entity(entities, "order_id")
        order_context = f" for order {order_id}" if order_id else ""

        if intent_label == "refund_request":
            response = (
                f"I can help review the refund request{order_context}. "
                f"Please share any purchase details so the {product} issue can be checked."
            )
        elif intent_label == "technical_issue":
            response = (
                f"I am sorry the {product} is not working as expected. "
                "Please share the exact error and recent steps so troubleshooting can start."
            )
        elif intent_label == "complaint" or label == "negative":
            response = (
                f"I am sorry about the experience{order_context}. "
                "I will help route this to the right next step."
            )
        elif intent_label == "praise" or label == "positive":
            response = "Thank you for sharing this feedback. I am glad the experience was positive."
        elif intent_label == "question":
            response = "Thanks for the question. I can help with the details you need."
        else:
            response = "Thanks for the message. I can help review it and suggest the next step."

        return {"response": response, "source": "template"}


def _first_entity(entities: dict[str, list[str]], key: str) -> str | None:
    values = entities.get(key, [])
    return values[0] if values else None


_default_generator = ResponseGenerator()


def generate_response(
    text: str,
    sentiment: dict[str, Any],
    intent: dict[str, Any],
    entities: dict[str, list[str]],
) -> dict[str, str]:
    return _default_generator.generate_response(text, sentiment, intent, entities)
