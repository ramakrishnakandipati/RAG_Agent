"""LangGraph state and the Pydantic schemas used for structured model output."""
from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class ContextExtraction(BaseModel):
    weather_impact: Literal["favours_indoor", "favours_outdoor", "neutral"]
    summary: str = Field(description="One sentence on what matters for this guest right now")


class BundleSelection(BaseModel):
    bundle_id: str
    rationale: str


class VisualPitch(BaseModel):
    visual_observations: str = Field(description="What is visible in the property card images")
    selling_points: list[str]
    sms_copy: str


class ReplyIntent(BaseModel):
    intent: Literal["ACCEPT", "COUNTER_OFFER", "DECLINE", "INQUIRY"]
    counter_amount: Optional[float] = None
    reply_text: str = ""


class ChartAudit(BaseModel):
    title_seen: str
    readable: bool
    key_observation: str
    issues: list[str]


class ConciergeState(TypedDict, total=False):
    reservation_id: str
    reservation: dict[str, Any]
    context: dict[str, Any]
    perks_stripped: list[str]
    offer: Optional[dict[str, Any]]
    dispatch: dict[str, Any]
    inbound_message: str
    reply: dict[str, Any]
    status: str                 # SENT, DEFERRED, BLOCKED, NO_OFFER, NEGOTIATING, ACCEPTED, DECLINED
    counter_rounds: int
    pending_price: Optional[float]
    charge_id: str
    trace: list[dict[str, Any]]
