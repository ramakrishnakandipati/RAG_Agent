"""FastMCP Server 3: destination forecast and local events (deterministic simulation, no external API)."""
from __future__ import annotations

import hashlib
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastmcp import FastMCP  # noqa: E402

import config  # noqa: E402

log = config.setup_logger("mcp.weather", "mcp_weather_events.log")
mcp = FastMCP("weather_events")

EVENT_CALENDAR = [
    ("Oceanfront Jazz Concert", "concert", "dining"),
    ("Global Fintech Conference", "conference", "late_checkout"),
    ("Art Deco Night Market", "festival", "dining"),
]


def _unit(*parts: str) -> float:
    digest = hashlib.sha256("|".join(parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def _days(check_in: str, check_out: str) -> list[date]:
    start, end = date.fromisoformat(check_in), date.fromisoformat(check_out)
    return [start + timedelta(days=i) for i in range(max(1, (end - start).days))]


def _events(location: str, check_in: str, check_out: str) -> list[dict[str, Any]]:
    events = []
    for day in _days(check_in, check_out):
        roll = _unit("event", location, day.isoformat())
        if roll < 0.22:
            name, kind, affects = EVENT_CALENDAR[int(roll / 0.22 * len(EVENT_CALENDAR)) % len(EVENT_CALENDAR)]
            events.append({"date": day.isoformat(), "name": name, "type": kind, "demand_impact": affects})
    return events


@mcp.tool
def get_stay_forecast(location: str, check_in: str, check_out: str, override_mode: str | None = None) -> dict[str, Any]:
    """Daily and arrival-day hourly forecast. override_mode: SUNNY, RAINY, CONFERENCE_PEAK or AUTO."""
    mode = (override_mode or "AUTO").upper()
    daily = []
    for day in _days(check_in, check_out):
        seed = day.isoformat()
        precip = round(_unit("rain", location, seed) * 90)
        temp = round(74 + _unit("temp", location, seed) * 16 - (10 if precip >= 50 else 0))
        if mode == "SUNNY":
            precip, temp = 5, 85
        elif mode == "RAINY":
            precip, temp = 80, 61
        daily.append({"date": seed, "temp_f": temp, "precip_prob": precip,
                      "uv_index": 2 if precip >= 50 else 8,
                      "condition": "RAINY" if precip >= 50 else "SUNNY"})
    first = daily[0]
    hourly = [{"hour": f"{h:02d}:00", "temp_f": first["temp_f"] - abs(14 - h) // 2, "precip_prob": first["precip_prob"]}
              for h in range(8, 21, 2)]
    condition = first["condition"]
    conference = any(e["type"] == "conference" for e in _events(location, check_in, check_out))
    if mode == "CONFERENCE_PEAK" or (mode == "AUTO" and condition != "RAINY" and conference):
        condition = "CONFERENCE_PEAK"
    return {"location": location, "mode": mode, "condition": condition, "temp_f": first["temp_f"],
            "precip_prob": first["precip_prob"], "uv_index": first["uv_index"], "daily": daily, "hourly": hourly}


@mcp.tool
def get_local_events(location: str, check_in: str, check_out: str) -> dict[str, Any]:
    """Concerts and conferences that affect dining and late-checkout demand."""
    return {"location": location, "events": _events(location, check_in, check_out)}


if __name__ == "__main__":
    log.info("Weather/Events MCP server starting")
    mcp.run(show_banner=False)
