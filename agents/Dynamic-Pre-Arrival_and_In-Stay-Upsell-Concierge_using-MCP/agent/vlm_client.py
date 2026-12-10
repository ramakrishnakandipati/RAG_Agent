"""Client for the locally served Qwen3-VL model (OpenAI-compatible: LM Studio, vLLM, SGLang, llama.cpp).

Fallback mode is deterministic and always labelled, so it can never be mistaken for model output.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any, TypeVar

from openai import APIError, BadRequestError, OpenAI
from PIL import Image
from pydantic import BaseModel, ValidationError

import config
from agent import prompts
from agent.state import ReplyIntent, VisualPitch

log = config.setup_logger("vlm", "api.log")
T = TypeVar("T", bound=BaseModel)


class VLMUnavailable(RuntimeError):
    """The model server is unreachable or did not return usable output."""


def encode_image(path: Path, max_side: int = 768) -> str:
    """Return a base64 PNG data URL, downscaled to keep the vision token count small."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def extract_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


# ---------------------------------------------------------------- strict keyword parsing
_STOP = re.compile(r"^\s*(stop|stopall|unsubscribe|cancel|quit|end)\s*[.!]*\s*$", re.I)
_DECLINE = re.compile(r"^\s*(no\b|nope\b|not (now|today|interested)|pass\b|decline)", re.I)
_CONFIRM = re.compile(
    r"^\s*(yes|yeah|yep|sure|ok|okay|confirm|book it|y)(\s*[,.!]*\s*(please|upgrade me|book it|thanks|"
    r"thank you|do it|sounds good|let'?s do it))*\s*[.!]*\s*$", re.I)


def is_opt_out(message: str) -> bool:
    return bool(_STOP.match(message))


def keyword_intent(message: str, price: float) -> ReplyIntent:
    """Conservative parser: only an unambiguous yes is treated as consent to charge."""
    if _CONFIRM.match(message):
        return ReplyIntent(intent="CONFIRM")
    if _DECLINE.match(message) and "?" not in message:
        return ReplyIntent(intent="DECLINE")
    return ReplyIntent(intent="INQUIRY", reply_text=(
        f"Happy to help. The offer is ${price:.0f}. Reply YES to book or NO to pass; "
        "the front desk can answer anything else."))


def require_explicit_yes(result: ReplyIntent, message: str, price: float) -> ReplyIntent:
    """Consent gate: a model's CONFIRM counts only if the message itself is a plain yes.

    The guest controls the message text and can steer the model, so the model alone never authorizes a charge.
    """
    if result.intent != "CONFIRM" or keyword_intent(message, price).intent == "CONFIRM":
        return result
    return ReplyIntent(intent="INQUIRY", reply_text=(
        f"Just to be sure before charging ${price:.0f}: reply YES to book, or NO to pass."))


class VLMClient:
    max_tokens = 700

    def __init__(self) -> None:
        self._client = OpenAI(base_url=config.VLM_BASE_URL, api_key=config.VLM_API_KEY,
                              timeout=config.VLM_TIMEOUT_S, max_retries=0)

    def health(self) -> dict[str, Any]:
        try:
            models = [m.id for m in self._client.with_options(timeout=4).models.list().data]
        except Exception as exc:  # any transport or protocol error means "not usable"
            return {"online": False, "base_url": config.VLM_BASE_URL, "model": config.VLM_MODEL,
                    "error": type(exc).__name__}
        wanted = config.VLM_MODEL.lower()
        found = any(m.lower() == wanted or m.lower().endswith("/" + wanted) for m in models)
        return {"online": found, "base_url": config.VLM_BASE_URL, "model": config.VLM_MODEL,
                "served_models": models}

    def _structured(self, messages: list[dict], schema: type[T]) -> tuple[T, dict[str, int]]:
        kwargs: dict[str, Any] = {"model": config.VLM_MODEL, "messages": messages,
                                  "temperature": 0.3, "max_tokens": self.max_tokens}
        response_format = {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "schema": schema.model_json_schema()}}
        try:
            try:
                response = self._client.chat.completions.create(**kwargs, response_format=response_format)
            except BadRequestError:  # server without JSON-schema support
                response = self._client.chat.completions.create(**kwargs)
        except APIError as exc:
            raise VLMUnavailable(f"{config.VLM_BASE_URL}: {exc}") from exc
        usage = response.usage
        tokens = {"prompt_tokens": usage.prompt_tokens if usage else 0,
                  "completion_tokens": usage.completion_tokens if usage else 0}
        parsed = schema.model_validate(extract_json(response.choices[0].message.content or ""))
        return parsed, tokens

    def visual_pitch(self, winner: dict[str, Any], context: dict[str, Any],
                     fallback: bool) -> tuple[VisualPitch, dict[str, Any]]:
        started = time.perf_counter()
        image = config.ROOT / winner["image_path"]
        if fallback:
            return self._fallback_pitch(winner, context), {"mode": "fallback", "latency_ms": 0.0}
        messages: list[dict] = [
            {"role": "system", "content": prompts.PITCH_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": encode_image(image)}},
                {"type": "text", "text": prompts.offer_facts(winner, context)}]}]
        price = f"${winner['final_price']:.0f}"
        problem = ""
        pitch: VisualPitch | None = None
        tokens: dict[str, int] = {}
        for attempt in (1, 2):
            try:
                pitch, tokens = self._structured(messages, VisualPitch)
            except (ValueError, ValidationError) as exc:
                problem = f"invalid JSON ({type(exc).__name__})"
            else:
                amounts = re.findall(r"\$\s?[\d,]+(?:\.\d+)?", pitch.sms_copy)
                if len(pitch.sms_copy) <= config.SMS_MAX_CHARS and amounts and all(
                        a.replace(" ", "") in (price, price + ".00") for a in amounts):
                    break
                problem = f"sms_copy must be <= 240 characters and contain only the amount {price}"
            if attempt == 1:
                messages.append({"role": "user", "content": f"Fix this and return the JSON again: {problem}"})
        if pitch is None:
            raise VLMUnavailable(f"model returned no usable output: {problem}")
        # A still non-compliant draft is passed on: the guardrail node blocks it.
        return pitch, {"mode": "live", "model": config.VLM_MODEL, "attempts": attempt, **tokens,
                       "latency_ms": round((time.perf_counter() - started) * 1000, 1)}

    def _fallback_pitch(self, winner: dict[str, Any], context: dict[str, Any]) -> VisualPitch:
        name = context.get("reservation", {}).get("guest_name", "there").split()[0]
        offer = winner["offer_name"]
        return VisualPitch(
            visual_observations=f"FALLBACK MODE: image not inspected by the model. Catalog item: {offer}.",
            sms_copy=f"Hi {name}! {offer} is available for ${winner['final_price']:.0f} total. "
                     "Reply YES to add it to your stay.",
            cta_keyword="YES", image_quality_ok=(config.ROOT / winner["image_path"]).exists())

    def parse_reply(self, message: str, offer: dict[str, Any], fallback: bool) -> tuple[ReplyIntent, dict[str, Any]]:
        price = float(offer["final_price"])
        if not fallback:
            facts = (f"Offer: {offer['offer_name']}\nPrice: ${price:.0f} total\n"
                     f"When: {offer.get('when', 'during the stay')}\nOffer SMS sent: {offer.get('sms_copy', '')}")
            started = time.perf_counter()
            try:
                result, tokens = self._structured(
                    [{"role": "system", "content": prompts.REPLY_SYSTEM},
                     {"role": "user", "content": f"{facts}\n\nGuest message:\n{message[:500]}"}], ReplyIntent)
                quoted = re.findall(r"\$\s?([\d,]+)", result.reply_text)
                if any(float(q.replace(",", "")) != price for q in quoted):
                    result.reply_text = keyword_intent("?", price).reply_text
                checked = require_explicit_yes(result, message, price)
                return checked, {"mode": "live", **tokens, "model_intent": result.intent,
                                 "consent_gate": "held" if checked is not result else "passed",
                                 "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
            except (VLMUnavailable, ValueError, ValidationError) as exc:
                log.warning("reply parsing fell back to keywords: %s", exc)
        return keyword_intent(message, price), {"mode": "fallback", "latency_ms": 0.0}
