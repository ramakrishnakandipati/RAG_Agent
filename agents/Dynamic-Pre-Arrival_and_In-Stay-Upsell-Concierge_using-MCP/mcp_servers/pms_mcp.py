"""FastMCP Server 1: property management (occupancy, housekeeping, loyalty perks, folio)."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastmcp import FastMCP  # noqa: E402

import config  # noqa: E402

log = config.setup_logger("mcp.pms", "mcp_pms.log")
mcp = FastMCP("pms")

UPGRADE_PRICE_FACTOR = 0.55  # share of the nightly rate difference charged for an upgrade


def _free_rooms(db, room_type: str, check_in: str, check_out: str, exclude_reservation: str = "") -> list[str]:
    """Rooms of a type with no overlapping active stay, ready rooms first."""
    rows = db.execute(
        """SELECT room_number FROM room_inventory WHERE room_type=? AND room_number NOT IN (
               SELECT room_number FROM reservations
               WHERE status IN ('CONFIRMED','IN_HOUSE') AND reservation_id<>? AND room_number IS NOT NULL
                 AND check_in < ? AND check_out > ?)
           ORDER BY CASE housekeeping_status WHEN 'INSPECTED' THEN 0 WHEN 'CLEAN' THEN 1 ELSE 2 END, room_number""",
        (room_type, exclude_reservation, check_out, check_in)).fetchall()
    return [r["room_number"] for r in rows]


@mcp.tool
def get_reservation_context(reservation_id: str) -> dict[str, Any]:
    """Guest profile, loyalty tier, complimentary perks, housekeeping readiness and rate code."""
    res = config.query_one("SELECT * FROM reservations WHERE reservation_id=?", (reservation_id,))
    if not res:
        return {"found": False, "reservation_id": reservation_id}
    room = config.query_one("SELECT housekeeping_status FROM room_inventory WHERE room_number=?",
                            (res["room_number"],))
    res["phone"] = config.mask_phone(res["phone"])
    perks = config.LOYALTY_PERKS.get(res["loyalty_tier"], [])
    return {"found": True, **res, "complimentary_perks": perks,
            "housekeeping_status": room["housekeeping_status"] if room else "UNKNOWN"}


@mcp.tool
def get_available_upgrades(check_in: str, check_out: str, current_tier: str) -> dict[str, Any]:
    """Upgrade options above current_tier (room type), withholding the last rooms for full-ADR walk-ins."""
    if current_tier not in config.ROOM_TIERS:
        return {"upgrades": [], "error": f"unknown room type {current_tier}"}
    nights = max(1, (date.fromisoformat(check_out) - date.fromisoformat(check_in)).days)
    rank = config.ROOM_TIERS.index(current_tier)
    upgrades: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    with config.get_db() as db:
        current = db.execute("SELECT nightly_rate, upgrade_cost FROM room_inventory WHERE room_type=? LIMIT 1",
                             (current_tier,)).fetchone()
        for room_type in config.ROOM_TIERS[rank + 1:rank + 3]:
            free = _free_rooms(db, room_type, check_in, check_out)
            sellable = len(free) - config.INVENTORY_BUFFER
            if sellable <= 0:
                withheld.append({"room_type": room_type, "free": len(free)})
                continue
            target = db.execute("SELECT nightly_rate, upgrade_cost, image_path, housekeeping_status "
                                "FROM room_inventory WHERE room_number=?", (free[0],)).fetchone()
            upgrades.append({
                "room_type": room_type, "room_number": free[0], "nights": nights, "sellable_rooms": sellable,
                "rack_price": float(round((target["nightly_rate"] - current["nightly_rate"])
                                          * UPGRADE_PRICE_FACTOR) * nights),
                "marginal_cost": float((target["upgrade_cost"] - current["upgrade_cost"]) * nights),
                "housekeeping_status": target["housekeeping_status"], "image_path": target["image_path"],
            })
    return {"upgrades": upgrades, "withheld_by_buffer": withheld, "inventory_buffer": config.INVENTORY_BUFFER}


@mcp.tool
def set_housekeeping_status(room_number: str, status: str) -> dict[str, Any]:
    """Operational event: housekeeping marks a room CLEAN, INSPECTED or DIRTY."""
    if status not in ("CLEAN", "INSPECTED", "DIRTY"):
        return {"updated": False, "error": "status must be CLEAN, INSPECTED or DIRTY"}
    with config.get_db(write=True) as db:
        cur = db.execute("UPDATE room_inventory SET housekeeping_status=? WHERE room_number=?", (status, room_number))
        row = db.execute("SELECT room_type FROM room_inventory WHERE room_number=?", (room_number,)).fetchone()
    return {"updated": cur.rowcount == 1, "room_number": room_number, "status": status,
            "room_type": row["room_type"] if row else None}


@mcp.tool
def post_folio_upgrade(reservation_id: str, new_room_type: str, addon_price: float, offer_id: str) -> dict[str, Any]:
    """Atomically move the room, post the itemized charge and mark the offer ACCEPTED (idempotent by offer_id)."""
    with config.get_db(write=True) as db:
        offer = db.execute("SELECT * FROM offer_history WHERE offer_id=? AND reservation_id=?",
                           (offer_id, reservation_id)).fetchone()
        if not offer or offer["category"] != "room" or offer["candidate_ref"] != new_room_type:
            return {"success": False, "reason": "no matching room offer"}
        posted = db.execute("SELECT * FROM folio_ledger WHERE offer_id=?", (offer_id,)).fetchone()
        res = db.execute("SELECT * FROM reservations WHERE reservation_id=?", (reservation_id,)).fetchone()
        if posted:
            return {"success": True, "already_posted": True, "room_number": res["room_number"],
                    "amount": posted["amount"], "folio_entry_id": posted["entry_id"]}
        if offer["status"] != "SENT":
            return {"success": False, "reason": f"offer is {offer['status']}"}
        if abs(offer["final_price"] - addon_price) > 0.005:
            return {"success": False, "reason": "price does not match the locked offer"}
        free = _free_rooms(db, new_room_type, res["check_in"], res["check_out"], reservation_id)
        if len(free) <= config.INVENTORY_BUFFER:
            return {"success": False, "reason": "sold out (inventory buffer reached)"}
        room = free[0]
        db.execute("UPDATE reservations SET room_type=?, room_number=? WHERE reservation_id=?",
                   (new_room_type, room, reservation_id))
        cur = db.execute("INSERT INTO folio_ledger (reservation_id,offer_id,description,category,amount,"
                         "marginal_cost,posted_at) VALUES (?,?,?,?,?,?,?)",
                         (reservation_id, offer_id, f"Room upgrade to {new_room_type} (room {room})", "room",
                          offer["final_price"], offer["marginal_cost"], config.utc_now()))
        db.execute("UPDATE offer_history SET status='ACCEPTED', responded_at=? WHERE offer_id=?",
                   (config.utc_now(), offer_id))
    log.info("posted upgrade %s for %s", offer_id, reservation_id)
    return {"success": True, "already_posted": False, "room_number": room, "amount": offer["final_price"],
            "folio_entry_id": cur.lastrowid}


if __name__ == "__main__":
    log.info("PMS MCP server starting")
    mcp.run(show_banner=False)
