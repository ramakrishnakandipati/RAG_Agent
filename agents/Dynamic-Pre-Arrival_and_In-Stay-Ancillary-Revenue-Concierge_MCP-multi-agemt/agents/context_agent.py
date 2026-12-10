"""Agent 1: guest context, weather and events, propensity scores."""
from __future__ import annotations

from agents import llm
from agents.state import ConciergeState, ContextExtraction
from mcp_servers import gateway

WET = {"rain", "heavy_rain"}


def run(state: ConciergeState) -> ConciergeState:
    rid = state["reservation_id"]
    guest = gateway.call("mcp-pms", "get_guest_reservation", reservation_id=rid)
    scores = gateway.call("mcp-pricing-ml", "score_propensity", reservation_id=rid)
    shifted = guest["weather"] != guest["previous_weather"]
    facts = (f"Phase: {guest['phase']}. Forecast: {guest['weather']} (was {guest['previous_weather']}). "
             f"Occupancy {guest['occupancy_pct']}%. Events: {', '.join(guest['events'])}. "
             f"Party of {guest['party_size']}, {guest['nights']} nights, local time {guest['local_time']}.")
    extracted, meta = llm.structured(ContextExtraction, "You summarise hotel guest context.", facts)
    impact = "favours_indoor" if guest["weather"] in WET else "favours_outdoor"
    summary = extracted.summary if extracted else (
        f"Forecast {'shifted to' if shifted else 'is'} {guest['weather'].replace('_', ' ')} "
        f"for a {guest['loyalty_tier']} guest on {guest['rate_code']}.")
    return {"reservation": guest, "context": {
        "weather_impact": impact,   # rules decide gating; the model only summarises
        "weather_shifted": shifted, "summary": summary, "propensity": scores, "engine": meta["engine"]}}
