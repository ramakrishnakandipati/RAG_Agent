"""Scripted end-to-end flows, two or more examples each, with metrics per stage and overall.

The examples run through the same graph, MCP servers and guardrails as live traffic. Their replies are
scripted, so conversion and revenue show what the system did, not how real guests would behave.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime
from typing import Any, Optional

from agents import config, llm
from agents.graph import Concierge
from mcp_servers import gateway, store

REPORT = config.LOG_DIR / "flow_metrics.json"
STAGES = {"context_node": "1. Context & propensity", "merchandising_node": "2. Merchandising & pitch",
          "gateway_node": "3. Policy gateway", "quiet_hours_release": "4. Quiet-hours release",
          "negotiation_node": "5. Negotiation & fulfilment"}

FLOWS = {
    "pre_arrival": {"title": "Flow A · Pre-arrival pivot and negotiation",
                    "description": "Forecast turns wet, an indoor bundle is priced and pitched, the guest negotiates."},
    "in_stay": {"title": "Flow B · In-stay offer with perk deduplication and quiet hours",
                "description": "Included perks are stripped, the message waits for 08:05, then the guest books."},
    "guardrail": {"title": "Flow C · Guardrail stops",
                  "description": "The system decides not to message the guest."},
}

# A step is ("trigger", overrides), ("release", None) or ("reply", text).
EXAMPLES = [
    {"id": "A1", "flow": "pre_arrival", "guest": "RES-1001", "title": "Counter-offer above the floor",
     "expected": "ACCEPTED", "steps": [("trigger", {}), ("reply", "Can we do $115?")]},
    {"id": "A2", "flow": "pre_arrival", "guest": "RES-1004", "title": "Low offer, counter, then yes",
     "expected": "ACCEPTED", "steps": [("trigger", {}), ("reply", "Would you take $85 for the spa + upgrade?"),
                                       ("reply", "Yes please")]},
    {"id": "B1", "flow": "in_stay", "guest": "RES-1002", "title": "Platinum guest at 22:15",
     "expected": "ACCEPTED", "steps": [("trigger", {}), ("release", None), ("reply", "YES")]},
    {"id": "B2", "flow": "in_stay", "guest": "RES-1005", "title": "Diamond guest asks a question first",
     "expected": "ACCEPTED", "steps": [("trigger", {}), ("release", None),
                                       ("reply", "Is the table inside or outside?"), ("reply", "YES")]},
    {"id": "C1", "flow": "guardrail", "guest": "RES-1003", "title": "Fatigue cap already reached",
     "expected": "BLOCKED", "steps": [("trigger", {})]},
    {"id": "C2", "flow": "guardrail", "guest": "RES-1006", "title": "Guest opts out, next offer is stopped",
     "expected": "BLOCKED", "steps": [("trigger", {}), ("reply", "STOP"), ("trigger", {})]},
]


def _headline(node: str, output: dict[str, Any]) -> str:
    """The one-line result of a stage."""
    if node == "context_node":
        scores = output["context"]["propensity"]
        best = max(scores, key=scores.get)
        return f"{output['context']['weather_impact'].replace('_', ' ')}; top propensity {best} {scores[best]:.0%}"
    if node == "merchandising_node":
        offer, stripped = output.get("offer"), output.get("perks_stripped", [])
        if not offer:
            return "no eligible offer"
        text = (f"${offer['price']:.0f} ({offer['discount_pct']:.0%} off ${offer['list_price']:.0f}), "
                f"floor ${offer['floor_price']:.0f}, P(accept) {offer['probability']:.0%}")
        return text + (f"; {len(stripped)} perk(s) stripped" if stripped else "")
    if node == "gateway_node":
        return output["dispatch"]["reason"]
    reply = output["reply"]
    charged = f", charged ${reply['charged']:.0f}" if reply["charged"] is not None else ""
    return f"{reply['intent']} -> {output['status']}{charged}"


def _stage(node: str, latency_ms: float, mcp: list, model: list, events: list, result: str) -> dict[str, Any]:
    return {"stage": STAGES[node], "node": node, "latency_ms": round(latency_ms, 1), "mcp_calls": len(mcp),
            "mcp_ms": round(sum(c["latency_ms"] for c in mcp), 1), "llm_calls": len(model),
            "llm_ms": round(sum(c["latency_ms"] for c in model), 1),
            "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in model),
            "guardrail_events": events, "result": result}


def _from_trace(entry: dict[str, Any]) -> dict[str, Any]:
    return _stage(entry["node"], entry["latency_ms"], entry["mcp_calls"], entry["llm_calls"],
                  entry["guardrail_events"], _headline(entry["node"], entry["output"]))


def run_example(concierge: Concierge, example: dict[str, Any]) -> dict[str, Any]:
    rid, stages, seen = example["guest"], [], 0
    snap: dict[str, Any] = {}
    offer: Optional[dict[str, Any]] = None
    started = time.perf_counter()
    for action, argument in example["steps"]:
        if action == "release":
            clock, calls, model, events = (time.perf_counter(), len(gateway.calls), len(llm.calls),
                                           len(store.session_events))
            snap = concierge.advance_clock(rid)
            stages.append(_stage("quiet_hours_release", (time.perf_counter() - clock) * 1000,
                                 gateway.calls[calls:], llm.calls[model:], store.session_events[events:],
                                 f"{snap['status']} at {snap['reservation']['local_time']}"))
            continue
        if action == "trigger":
            snap, seen = concierge.trigger(rid, **argument), 0
        else:
            snap = concierge.reply(rid, argument)
        stages += [_from_trace(entry) for entry in snap["trace"][seen:]]
        seen = len(snap["trace"])
        offer = snap["offer"] or offer

    folio = snap["reservation"]["folio"]
    revenue = sum(line["amount"] for line in folio)
    delivered = any(m["role"] == "concierge" and m["status"] != "DEFERRED" for m in snap["messages"])
    return {
        "id": example["id"], "flow": example["flow"], "title": example["title"], "reservation_id": rid,
        "guest": snap["reservation"]["guest_name"], "expected": example["expected"], "outcome": snap["status"],
        "passed": snap["status"] == example["expected"], "stages": stages,
        "messages": [{k: m[k] for k in ("role", "text", "status", "local_time")} for m in snap["messages"]],
        "metrics": {
            "total_ms": round((time.perf_counter() - started) * 1000, 1), "stages": len(stages),
            "mcp_calls": sum(s["mcp_calls"] for s in stages), "llm_calls": sum(s["llm_calls"] for s in stages),
            "llm_ms": round(sum(s["llm_ms"] for s in stages), 1), "tokens": sum(s["tokens"] for s in stages),
            "guardrail_events": sum(len(s["guardrail_events"]) for s in stages),
            "offer_delivered": delivered, "accepted": bool(folio), "revenue": revenue,
            "margin": revenue - (offer["unit_cost"] if folio else 0),
            "discount_given": (offer["list_price"] - revenue) if folio else 0,
        }}


def _totals(examples: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [e["metrics"] for e in examples]
    total = lambda key: round(sum(m[key] for m in metrics), 1)  # noqa: E731
    delivered, accepted = sum(m["offer_delivered"] for m in metrics), sum(m["accepted"] for m in metrics)
    return {"examples": len(examples), "passed": sum(e["passed"] for e in examples),
            "offers_delivered": delivered, "accepted": accepted,
            "conversion_pct": round(100 * accepted / delivered, 1) if delivered else 0.0,
            "revenue": total("revenue"), "margin": total("margin"), "discount_given": total("discount_given"),
            "avg_example_ms": round(total("total_ms") / len(metrics), 1), "mcp_calls": total("mcp_calls"),
            "llm_calls": total("llm_calls"), "llm_ms": total("llm_ms"), "tokens": total("tokens"),
            "guardrail_events": total("guardrail_events")}


def summarise(examples: list[dict[str, Any]]) -> dict[str, Any]:
    stages = [s for e in examples for s in e["stages"]]
    per_stage = []
    for node, label in STAGES.items():
        rows = [s for s in stages if s["node"] == node]
        if rows:
            per_stage.append({"stage": label, "runs": len(rows),
                              "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 1),
                              "max_latency_ms": max(r["latency_ms"] for r in rows),
                              "mcp_calls": sum(r["mcp_calls"] for r in rows),
                              "llm_calls": sum(r["llm_calls"] for r in rows),
                              "tokens": sum(r["tokens"] for r in rows),
                              "guardrail_events": sum(len(r["guardrail_events"]) for r in rows)})
    return {"overall": _totals(examples),
            "per_flow": [{"flow": FLOWS[key]["title"], **_totals([e for e in examples if e["flow"] == key])}
                         for key in FLOWS],
            "per_stage": per_stage,
            "guardrails": dict(Counter(event for s in stages for event in s["guardrail_events"]))}


def run_all(concierge: Concierge) -> dict[str, Any]:
    """Start from a clean demo state so every run is comparable."""
    with concierge.lock:
        concierge.reset()
        examples = [run_example(concierge, e) for e in EXAMPLES]
    engine = config.LLM_MODEL if llm.health().get("online") else "rule-based fallback"
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"), "engine": engine,
              "flows": FLOWS, "examples": examples, **summarise(examples)}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load() -> Optional[dict[str, Any]]:
    return json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else None
