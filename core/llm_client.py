"""Lightweight OpenAI-compatible JSON chat client for Groq (free tier) / OpenAI.

Uses httpx directly (no heavy SDK overhead) and strips reasoning tags
(e.g. `<think>...</think>`) emitted by Qwen reasoning models before JSON parsing.
"""
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import settings

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


def _strip_code_fences_and_think(content: str) -> str:
    """Remove `<think>...</think>` blocks and Markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _extract_json_object(content: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from LLM text output robustly."""
    cleaned = _strip_code_fences_and_think(content)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost {...} object
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def call_llm_json(
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 700,
    timeout: float = 25.0,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Call the resolved LLM provider requesting structured JSON.

    Returns (parsed_dict_or_None, provider_name).
    Never raises unhandled network exceptions so callers can fall back cleanly.
    """
    provider = settings.resolve_llm_provider()
    if provider == "groq":
        url = GROQ_CHAT_URL
        api_key = settings.GROQ_API_KEY
        model = settings.GROQ_MODEL
    elif provider == "openai":
        url = OPENAI_CHAT_URL
        api_key = settings.OPENAI_API_KEY
        model = settings.OPENAI_MODEL
    else:
        return None, "rule_based"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)

        # Some models reject response_format=json_object; retry once without it.
        if resp.status_code == 400:
            payload.pop("response_format", None)
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)

        if resp.status_code != 200:
            logger.warning("LLM (%s) returned HTTP %s", provider, resp.status_code)
            return None, f"{provider}_error_fallback"

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None, f"{provider}_empty_fallback"

        content = (choices[0].get("message") or {}).get("content") or ""
        parsed = _extract_json_object(content)
        if parsed is None:
            logger.warning("LLM (%s) output was not valid JSON.", provider)
            return None, f"{provider}_invalid_json_fallback"

        return parsed, f"{provider}:{model}"
    except Exception as exc:
        logger.warning("LLM (%s) request failed: %s", provider, type(exc).__name__)
        return None, f"{provider}_exception_fallback"
