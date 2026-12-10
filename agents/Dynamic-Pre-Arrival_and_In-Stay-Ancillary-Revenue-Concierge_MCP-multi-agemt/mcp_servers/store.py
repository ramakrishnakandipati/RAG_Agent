"""In-memory property state shared by the MCP servers, plus the guardrail audit trail."""
from __future__ import annotations

import copy
import csv
import json
import math
import threading
from datetime import datetime
from typing import Any

from agents import config
from data import synthetic_generator as gen

AUDIT_CSV = config.LOG_DIR / "guardrail_audit.csv"
AUDIT_FIELDS = ["timestamp", "event", "reservation_id", "guardrail", "detail"]
lock = threading.RLock()
reservations: dict[str, dict[str, Any]] = {}
inventory: dict[str, dict[str, int]] = {}
bookings: set[tuple[str, str]] = set()
session_events: list[str] = []   # guardrail events since start-up


def reset() -> None:
    """Reload guests and inventory. The audit log is history and is kept."""
    with lock:
        if not gen.RESERVATIONS_JSON.exists():
            gen.main()
        rows = json.loads(gen.RESERVATIONS_JSON.read_text(encoding="utf-8"))
        reservations.clear()
        reservations.update({r["reservation_id"]: r for r in rows})
        inventory.clear()
        inventory.update(copy.deepcopy(config.RULES["inventory"]))
        bookings.clear()


def reset_reservation(reservation_id: str) -> None:
    """Restore one guest and release anything they booked, so a demo flow can be replayed."""
    with lock:
        rows = json.loads(gen.RESERVATIONS_JSON.read_text(encoding="utf-8"))
        original = next(r for r in rows if r["reservation_id"] == reservation_id)
        for booked in [b for b in bookings if b[0] == reservation_id]:
            inventory[booked[1]]["available"] += 1
            bookings.discard(booked)
        reservations[reservation_id] = original


def get(reservation_id: str) -> dict[str, Any]:
    if reservation_id not in reservations:
        raise KeyError(f"unknown reservation {reservation_id}")
    return reservations[reservation_id]


def audit(event: str, reservation_id: str, guardrail: str, detail: str) -> dict[str, str]:
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "event": event,
           "reservation_id": reservation_id, "guardrail": guardrail, "detail": detail}
    with lock:
        new = not AUDIT_CSV.exists()
        with AUDIT_CSV.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        session_events.append(event)
    config.get_logger("guardrail").info("%s %s %s", event, reservation_id, detail)
    return row


def audit_rows(limit: int = 500) -> list[dict[str, str]]:
    if not AUDIT_CSV.exists():
        return []
    with lock, AUDIT_CSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))[-limit:]


def availability(resource: str, reservation_id: str = "-") -> dict[str, Any]:
    """Guardrail 2: hold back a share of total capacity so walk-in VIPs are never blocked."""
    unit = inventory[resource]
    buffer = math.ceil(round(unit["total"] * config.RULES["guardrails"]["inventory_buffer_pct"], 6))
    sellable = max(0, unit["available"] - buffer)
    if reservation_id != "-":
        audit("BUFFER_HOLDBACK", reservation_id, "inventory_buffer",
              f"{resource}: available={unit['available']} total={unit['total']} held={buffer} sellable={sellable}")
    return {"resource": resource, "total": unit["total"], "available": unit["available"],
            "held_back": buffer, "sellable": sellable}


def book(reservation_id: str, resource: str) -> dict[str, Any]:
    """Idempotent: a retried or resumed step cannot consume a second unit."""
    with lock:
        if (reservation_id, resource) in bookings:
            return {"booked": True, "resource": resource, "already_booked": True}
        if availability(resource)["sellable"] < 1:
            audit("BOOKING_REFUSED", reservation_id, "inventory_buffer", f"{resource}: no sellable units")
            return {"booked": False, "resource": resource, "reason": "no sellable inventory"}
        inventory[resource]["available"] -= 1
        bookings.add((reservation_id, resource))
        return {"booked": True, "resource": resource, "already_booked": False}


reset()
