"""Provider-agnostic LLM client.

Providers (settings.llm_provider, case-insensitive):
- anthropic: Anthropic Messages API (settings.llm_api_key or ANTHROPIC_API_KEY)
- openai / openrouter / openai-compatible: Chat Completions API.
  base_url from LLM_BASE_URL, else https://openrouter.ai/api/v1 for
  "openrouter", https://api.openai.com/v1 for "openai".
  Key resolution order: LLM_API_KEY, then OPENROUTER_API_KEY /
  OPENAI_API_KEY matching the provider. Auto-detection: if no provider is
  configured (or .env sets "anthropic" but LLM_MODEL/LLM_API_KEY are empty)
  and OPENROUTER_API_KEY exists, openrouter is used.
All calls are temperature-0 by default and disk-cached by (model, prompt hash).
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

from src.config import logger, settings


def _resolve_provider() -> str:
    p = (settings.llm_provider or "").strip().lower()
    if p in ("openai-compatible", "openai_compatible", "compatible"):
        return "openai-compatible"
    if p in ("openrouter", "openai", "anthropic"):
        # Fall through to auto-heal below only when the configured provider
        # has neither key nor model available.
        if (
            p == "anthropic"
            and not (settings.llm_api_key or os.getenv("ANTHROPIC_API_KEY"))
            and os.getenv("OPENROUTER_API_KEY")
        ):
            return "openrouter"
        if p == "anthropic" and settings.llm_api_key and settings.llm_model:
            return "anthropic"
        if p in ("openrouter", "openai"):
            return p
        return p
    if os.getenv("OPENROUTER_API_KEY"):
        return "openrouter"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "anthropic"


def _resolve_key(provider: str) -> str:
    if settings.llm_api_key:
        return settings.llm_api_key
    if provider == "openrouter":
        return os.getenv("OPENROUTER_API_KEY", "")
    if provider in ("openai", "openai-compatible"):
        return (
            os.getenv("OPENAI_API_KEY", "")
            or os.getenv("OPENROUTER_API_KEY", "")
        )
    return (
        os.getenv("OMNIROUTE_API_KEY", "")
        or os.getenv("ANTHROPIC_API_KEY", "")
    )


def _resolve_base_url(provider: str) -> str:
    if settings.llm_base_url:
        return settings.llm_base_url.rstrip("/")
    if os.getenv("LLM_BASE_URL"):
        return os.getenv("LLM_BASE_URL").rstrip("/")
    if provider == "openrouter":
        return "https://openrouter.ai/api/v1"
    return "https://api.openai.com/v1"


def get_cache_path(model: str, prompt_hash: str) -> Path:
    cache_dir = settings.data_dir / "cache" / "llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return cache_dir / f"{safe}_{prompt_hash}.json"


def _cache_key(system: str, user: str, images) -> str:
    prompt_key = f"{system}|||{user}|||{json.dumps(images or [], default=str)}|||t0"
    return hashlib.sha256(prompt_key.encode("utf-8")).hexdigest()[:16]


def _anthropic_text(system, user, images, temperature) -> str:
    import anthropic

    model = settings.llm_model
    key = _resolve_key("anthropic")
    client_kwargs = {"api_key": key or None}
    base_url = _resolve_base_url("anthropic")
    if settings.llm_base_url or os.getenv("LLM_BASE_URL"):
        client_kwargs["base_url"] = base_url
    client_kwargs.setdefault("timeout", 45.0)
    client = anthropic.Anthropic(**client_kwargs)
    content: List[Dict[str, Any]] = []
    if images:
        content.extend(images)
    content.append({"type": "text", "text": user})
    response = client.messages.create(
        model=model,
        max_tokens=8192,
        extra_body={"temperature": temperature},
        system=system,
        messages=[{"role": "user", "content": content}],
    )
    if getattr(response, "usage", None):
        u = response.usage
        logger.info(
            "LLM usage(anthropic): input=%s output=%s",
            getattr(u, "input_tokens", "?"),
            getattr(u, "output_tokens", "?"),
        )
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")


def _openai_text(system, user, images, temperature) -> str:
    import httpx

    provider = _resolve_provider()
    model = settings.llm_model
    key = _resolve_key(provider)
    base = _resolve_base_url(provider)
    messages: List[Dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    if images:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": user}]
        for img in images:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": img.get("image_url", {}).get("url", "")}
                    if "image_url" in img
                    else {"url": str(img)},
                }
            )
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": user})
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": 8192}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://localhost"
        headers["X-Title"] = "icmr-kg-qa"
    last_err = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=120) as client:
                r = client.post(f"{base}/chat/completions", headers=headers, json=payload)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(2**attempt)
                continue
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            if usage:
                logger.info(
                    "LLM usage(%s): prompt=%s completion=%s",
                    provider,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                )
            return data["choices"][0]["message"]["content"] or ""
        except Exception as e:  # noqa: BLE001 - retry then raise
            last_err = e
            if attempt < 2:
                time.sleep(2**attempt)
                continue
            raise
    raise RuntimeError(f"LLM call failed: {last_err}")  # pragma: no cover


def complete_text(
    system: str, user: str, images: Optional[List[Dict[str, Any]]] = None, temperature: float = 0.0
) -> str:
    if not settings.llm_model:
        raise ValueError("LLM_MODEL is not set.")
    cache_file = get_cache_path(settings.llm_model, _cache_key(system, user, images))
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)["response"]
        except Exception:
            pass
    provider = _resolve_provider()
    if provider == "anthropic":
        text = _anthropic_text(system, user, images, temperature)
    else:
        text = _openai_text(system, user, images, temperature)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"response": text, "provider": provider, "model": settings.llm_model}, f, indent=2)
    except Exception:
        pass
    return text


def _strip_fences(text: str) -> str:
    cleaned = text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```")[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```")[0].strip()
    # Tolerate leading prose: first {...} block.
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def complete_json(
    system: str,
    user: str,
    schema_class: Type[BaseModel],
    images: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """JSON-only call validated against a Pydantic schema; retries 3x feeding back the error."""
    current_user_prompt = user
    last_error: Optional[Exception] = None
    for attempt in range(2):
        try:
            text_res = complete_text(system, current_user_prompt, images, temperature)
            data = json.loads(_strip_fences(text_res))
            validated = schema_class(**data) if isinstance(data, dict) else schema_class.model_validate(data)
            return validated.model_dump()
        except Exception as e:  # noqa: BLE001
            last_error = e
            logger.warning("JSON validation/parsing attempt %d failed: %s", attempt + 1, e)
            current_user_prompt = (
                f"{user}\n\n[Previous attempt failed with validation error: {e}. "
                "Return ONLY valid JSON adhering strictly to the schema.]"
            )
    raise RuntimeError(f"Failed to obtain valid JSON adhering to schema after 2 attempts. Last error: {last_error}")
