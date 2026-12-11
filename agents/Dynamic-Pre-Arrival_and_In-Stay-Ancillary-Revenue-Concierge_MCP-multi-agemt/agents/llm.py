"""Qwen3-VL client (OpenAI-compatible server) with a labelled deterministic fallback.

The model writes copy, reads images, classifies replies and audits charts. It never sets prices,
passes guardrails or authorises a charge; callers validate everything it returns.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any, Optional, TypeVar

from openai import BadRequestError, OpenAI
from PIL import Image
from pydantic import BaseModel

from agents import config

log = config.get_logger("llm")
T = TypeVar("T", bound=BaseModel)
_health_cache: tuple[float, dict[str, Any]] | None = None
calls: list[dict[str, Any]] = []   # one entry per successful model call
failures: list[str] = []            # schema name per failed attempt


def _client(timeout: float) -> OpenAI:
    return OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=timeout, max_retries=0)


def health(refresh: bool = False) -> dict[str, Any]:
    global _health_cache
    info = {"base_url": config.LLM_BASE_URL, "model": config.LLM_MODEL, "mode": config.llm_mode()}
    if config.llm_mode() == "fallback":
        return {**info, "online": False, "error": "LLM_MODE=fallback"}
    if not refresh and _health_cache and time.time() - _health_cache[0] < 15:
        return _health_cache[1]
    try:
        models = [m.id for m in _client(3).models.list().data]
        wanted = config.LLM_MODEL.lower()
        online = any(m.lower() == wanted or m.lower().endswith("/" + wanted.split("/")[-1]) for m in models)
        info.update(online=online, served_models=models)
    except Exception as exc:  # any transport or protocol error means "not usable"
        info.update(online=False, error=type(exc).__name__)
    _health_cache = (time.time(), info)
    return info


def encode_image(path: Path, max_side: int = 768) -> str:
    """Downscaled PNG data URL, which keeps the vision token count inside the context window."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _extract_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


def structured(schema: type[T], system: str, user: str, images: Optional[list[Path]] = None,
               max_tokens: int = 0) -> tuple[Optional[T], dict[str, Any]]:
    """Return (parsed object or None, metadata). None tells the caller to use its rule-based path."""
    meta: dict[str, Any] = {"engine": "fallback", "latency_ms": 0.0}
    if not health().get("online"):
        return None, meta
    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": encode_image(p)}}
                                     for p in (images or []) if config.LLM_VISION and Path(p).exists()]
    content.append({"type": "text", "text": user})
    kwargs: dict[str, Any] = {
        "model": config.LLM_MODEL, "temperature": 0.2, "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
        "messages": [{"role": "system", "content": system + " Reply with one JSON object only."},
                     {"role": "user", "content": content}]}
    response_format = {"type": "json_schema",
                       "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
    started = time.perf_counter()
    client = _client(config.LLM_TIMEOUT_S)
    for attempt in (1, 2):
        try:
            try:
                response = client.chat.completions.create(**kwargs, response_format=response_format)
            except BadRequestError:  # server without JSON-schema support
                response = client.chat.completions.create(**kwargs)
            parsed = schema.model_validate(_extract_json(response.choices[0].message.content or ""))
            usage = response.usage
            meta = {"engine": config.LLM_MODEL, "attempts": attempt,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
            calls.append({**meta, "schema": schema.__name__,
                          "prompt_tokens": usage.prompt_tokens if usage else 0,
                          "completion_tokens": usage.completion_tokens if usage else 0})
            return parsed, meta
        except Exception as exc:  # model trouble must never break a guest flow
            failures.append(schema.__name__)
            log.warning("%s attempt %d failed: %s", schema.__name__, attempt, exc)
    return None, meta
