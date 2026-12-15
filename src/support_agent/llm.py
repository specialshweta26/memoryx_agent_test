"""The chat model: any OpenAI-compatible endpoint (OpenAI, Azure OpenAI, Ollama, vLLM, Groq,
OpenRouter, or the Memoryx server's own model at ``{MEMORYX_URL}/api/v1/llm``)."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from support_agent.config import Settings


def chat_model(settings: Settings) -> ChatOpenAI:
    settings.require("llm_api_key")
    return ChatOpenAI(model=settings.llm_model, base_url=settings.llm_base_url, api_key=settings.llm_api_key, temperature=0)
