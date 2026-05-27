"""Streamlit frontend for the SentimentFlow FastAPI pipeline."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st


DEFAULT_API_URL = "http://127.0.0.1:8000"


def run_pipeline(api_url: str, text: str) -> dict[str, Any]:
    endpoint = f"{api_url.rstrip('/')}/pipeline"
    with httpx.Client(timeout=30.0) as client:
        response = client.post(endpoint, json={"text": text})
        response.raise_for_status()
        return response.json()


def render_entities(entities: dict[str, list[str]]) -> None:
    populated = {key: values for key, values in entities.items() if values}
    if not populated:
        st.caption("No entities detected.")
        return

    for entity_type, values in populated.items():
        label = entity_type.replace("_", " ").title()
        st.write(f"**{label}**: {', '.join(values)}")


def main() -> None:
    st.set_page_config(page_title="SentimentFlow", layout="centered")
    st.title("SentimentFlow")

    api_url = st.text_input(
        "FastAPI base URL",
        value=os.getenv("SENTIMENTFLOW_API_URL", DEFAULT_API_URL),
    )
    text = st.text_area(
        "Input text",
        value="My order arrived late and the product is broken. I want a refund.",
        height=140,
    )

    if st.button("Run pipeline", type="primary"):
        cleaned = text.strip()
        if not cleaned:
            st.error("Enter text before running the pipeline.")
            return

        with st.spinner("Calling SentimentFlow API..."):
            try:
                result = run_pipeline(api_url, cleaned)
            except httpx.ConnectError:
                st.error(f"Could not connect to FastAPI at {api_url}. Start the API first.")
                return
            except httpx.HTTPStatusError as exc:
                detail = exc.response.text
                st.error(f"API request failed with {exc.response.status_code}: {detail}")
                return
            except httpx.HTTPError as exc:
                st.error(f"API request failed: {exc}")
                return

        sentiment = result.get("sentiment", {})
        intent = result.get("intent", {})
        entities = result.get("entities", {})

        st.subheader("Response")
        st.write(result.get("response", "No response returned."))

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Sentiment", str(sentiment.get("label", "unknown")).title())
            st.caption(f"Score: {sentiment.get('score', 'n/a')}")
        with col2:
            intent_label = str(intent.get("intent", "unknown")).replace("_", " ").title()
            st.metric("Intent", intent_label)
            st.caption(f"Confidence: {intent.get('confidence', 'n/a')}")

        st.subheader("Entities")
        render_entities(entities)

        with st.expander("Raw pipeline output"):
            st.json(result)


if __name__ == "__main__":
    main()
