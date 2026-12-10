"""LangGraph state schema and Pydantic structured-output models."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class VisualPitch(BaseModel):
    """Structured output of the Qwen3-VL visual pitch node."""

    visual_observations: str = Field(min_length=10, description="Concrete details visible in the image")
    sms_copy: str = Field(min_length=10, description="Outbound SMS, at most 260 characters")
    cta_keyword: str = "YES"
    image_quality_ok: bool = True


class ReplyIntent(BaseModel):
    """Structured output of the guest reply parser."""

    intent: Literal["CONFIRM", "DECLINE", "INQUIRY"]
    reply_text: str = ""


class AuditCheck(BaseModel):
    name: str
    passed: bool
    detail: str


class ConciergeState(TypedDict, total=False):
    reservation_id: str
    thread_id: str
    offer_id: str
    phase: Literal["pre_arrival", "in_stay"]
    weather_override: str
    event_type: str
    released_room_type: str
    fallback_mode: bool

    context: dict[str, Any]
    candidates: list[dict[str, Any]]
    suppressed: list[dict[str, str]]
    winner: dict[str, Any] | None
    pitch: dict[str, Any] | None
    vlm_meta: dict[str, Any] | None
    audit: dict[str, Any] | None

    status: str  # NO_OFFER | BLOCKED | SENT | ACCEPTED | DECLINED | EXPIRED | OPTED_OUT
    reply_message: str
    intent: str
    outbound_reply: str
    receipt: dict[str, Any] | None
