"""Central policy gateway: every tool call and every proactive message passes through here."""
from __future__ import annotations

import asyncio
import time
from typing import Any

from fastmcp import Client

from agents import config
from mcp_servers import mcp_pms, mcp_pos_spa, mcp_pricing_ml, store

SERVERS = {"mcp-pms": mcp_pms.mcp, "mcp-pos-spa": mcp_pos_spa.mcp, "mcp-pricing-ml": mcp_pricing_ml.mcp}
calls: list[dict[str, Any]] = []
log = config.get_logger("gateway")


async def _call(server: str, tool: str, args: dict[str, Any]) -> Any:
    async with Client(SERVERS[server]) as client:
        return (await client.call_tool(tool, args)).structured_content


def call(server: str, tool: str, **args: Any) -> Any:
    """Invoke an MCP tool over FastMCP's in-memory transport and record it for the trace view."""
    started = time.perf_counter()
    result = asyncio.run(_call(server, tool, args))
    calls.append({"server": server, "tool": tool, "args": args, "result": result,
                  "latency_ms": round((time.perf_counter() - started) * 1000, 1)})
    del calls[:-1000]
    log.info("%s.%s %s", server, tool, args.get("reservation_id", ""))
    return result


def _hour(local_time: str) -> int:
    return int(local_time.split(":")[0])


def is_quiet(local_time: str) -> bool:
    rules = config.RULES["guardrails"]
    hour = _hour(local_time)
    return hour >= rules["quiet_start_hour"] or hour < rules["quiet_end_hour"]


def dispatch(reservation_id: str) -> dict[str, Any]:
    """Guardrail 3: fatigue cap and quiet hours for proactive messages. Counts only what is sent."""
    rules = config.RULES["guardrails"]
    with store.lock:
        guest = store.get(reservation_id)
        sent = guest["proactive_messages_sent"]
        if guest.get("opted_out"):
            store.audit("OPT_OUT_BLOCKED", reservation_id, "consent", "guest opted out")
            return {"decision": "BLOCKED", "reason": "OPT_OUT_BLOCKED"}
        if sent >= rules["fatigue_cap"]:
            store.audit("FATIGUE_CAP_BLOCKED", reservation_id, "fatigue_cap",
                        f"proactive_messages_sent={sent} cap={rules['fatigue_cap']}")
            return {"decision": "BLOCKED", "reason": "FATIGUE_CAP_BLOCKED"}
        if is_quiet(guest["local_time"]):
            store.audit("QUIET_HOURS_DEFERRED", reservation_id, "quiet_hours",
                        f"local_time={guest['local_time']} scheduled for {rules['release_time']}")
            return {"decision": "DEFERRED", "reason": "QUIET_HOURS_DEFERRED",
                    "scheduled_for": rules["release_time"]}
        guest["proactive_messages_sent"] = sent + 1
        return {"decision": "SENT", "reason": "ALLOWED", "channel": guest["channel"]}
