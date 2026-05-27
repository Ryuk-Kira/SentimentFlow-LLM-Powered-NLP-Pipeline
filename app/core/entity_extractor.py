"""Entity extraction stage for SentimentFlow."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv


load_dotenv()


ENTITY_TYPES = ("product", "issue", "brand", "person", "location", "date", "order_id")

KNOWN_BRANDS = (
    "Apple",
    "Amazon",
    "Dell",
    "Google",
    "HP",
    "Lenovo",
    "Microsoft",
    "Nike",
    "Samsung",
    "Sony",
    "Tesla",
)

ISSUE_TERMS = (
    "broken",
    "crash",
    "crashes",
    "defective",
    "delay",
    "error",
    "late",
    "login",
    "not working",
    "refund",
    "slow",
    "stuck",
)

PRODUCT_TERMS = (
    "app",
    "device",
    "headphones",
    "item",
    "laptop",
    "order",
    "phone",
    "product",
    "service",
    "subscription",
)


class EntityExtractor:
    def __init__(self, use_llm: bool | None = None) -> None:
        self.use_llm = (
            os.getenv("OPENAI_API_KEY") is not None
            if use_llm is None
            else use_llm
        )
        self.model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._chain: Any | None = None

    def extract_entities(self, text: str) -> dict[str, list[str]]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty.")

        if self.use_llm:
            llm_result = self._extract_with_langchain(cleaned)
            if llm_result is not None:
                return llm_result

        return self._extract_with_heuristics(cleaned)

    def _extract_with_langchain(self, text: str) -> dict[str, list[str]] | None:
        try:
            if self._chain is None:
                from langchain_core.output_parsers import StrOutputParser
                from langchain_core.prompts import ChatPromptTemplate
                from langchain_openai import ChatOpenAI

                prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "Extract entities from the user message as JSON with these keys: "
                            "product, issue, brand, person, location, date, order_id. "
                            "Each value must be a list of strings. Return only JSON.",
                        ),
                        ("human", "{text}"),
                    ]
                )
                llm = ChatOpenAI(model=self.model_name, temperature=0)
                self._chain = prompt | llm | StrOutputParser()

            raw = str(self._chain.invoke({"text": text})).strip()
            parsed = json.loads(raw)
            return _normalize_entities(parsed)
        except Exception:
            return None

    def _extract_with_heuristics(self, text: str) -> dict[str, list[str]]:
        entities: dict[str, list[str]] = {entity_type: [] for entity_type in ENTITY_TYPES}
        lower = text.lower()

        for brand in KNOWN_BRANDS:
            if re.search(rf"\b{re.escape(brand)}\b", text, flags=re.IGNORECASE):
                entities["brand"].append(brand)

        for issue in ISSUE_TERMS:
            if issue in lower:
                entities["issue"].append(issue)

        for product in PRODUCT_TERMS:
            if re.search(rf"\b{re.escape(product)}\b", lower):
                entities["product"].append(product)

        order_patterns = [
            r"\border(?:\s*id)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9-]{4,})\b",
            r"\b#([A-Z0-9][A-Z0-9-]{4,})\b",
        ]
        for pattern in order_patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                if _looks_like_order_id(match):
                    entities["order_id"].append(match.upper())

        date_pattern = (
            r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
            r"[a-z]*\s+\d{1,2}(?:,\s*\d{4})?)\b"
        )
        entities["date"].extend(re.findall(date_pattern, text, flags=re.IGNORECASE))

        person_patterns = [
            r"\bmy name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
            r"\bi am\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
            r"\bi'm\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        ]
        for pattern in person_patterns:
            for match in re.findall(pattern, text):
                entities["person"].append(match)

        location_patterns = [
            r"\bin\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
            r"\bfrom\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
        ]
        for pattern in location_patterns:
            for match in re.findall(pattern, text):
                if match not in KNOWN_BRANDS:
                    entities["location"].append(match)

        return _normalize_entities(entities)


def _normalize_entities(raw_entities: dict[str, Any]) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {entity_type: [] for entity_type in ENTITY_TYPES}
    for entity_type in ENTITY_TYPES:
        values = raw_entities.get(entity_type, [])
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            values = []

        seen = set()
        for value in values:
            cleaned = str(value).strip()
            if cleaned and cleaned.lower() not in seen:
                normalized[entity_type].append(cleaned)
                seen.add(cleaned.lower())

    return normalized


def _looks_like_order_id(value: str) -> bool:
    cleaned = value.strip()
    return bool(re.search(r"\d", cleaned)) or "-" in cleaned


_default_extractor = EntityExtractor()


def extract_entities(text: str) -> dict[str, list[str]]:
    return _default_extractor.extract_entities(text)
