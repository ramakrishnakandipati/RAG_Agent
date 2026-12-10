"""FastMCP Server 2: spa treatments, dining reservations, cabanas, late checkout and slot locking."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastmcp import FastMCP  # noqa: E402

import config  # noqa: E402

log = config.setup_logger("mcp.pos", "mcp_pos_spa.log")
mcp = FastMCP("pos_spa")


@mcp.tool
def get_open_slots(category: str, date: str, party_size: int = 1) -> dict[str, Any]:
    """Open spa, dining, cabana or late_checkout slots, one per product, with price, cost and image."""
    slots = config.query(
        """SELECT slot_id, category, name, slot_date, start_time, capacity, rack_price, marginal_cost,
                  indoor, image_path, COUNT(*) AS open_count
           FROM pos_slots WHERE category=? AND slot_date=? AND status='open' AND capacity>=?
           GROUP BY name ORDER BY name""",
        (category, date, min(party_size, 4) if category != "spa" else 1))
    if category == "spa" and party_size < 2:
        slots = [s for s in slots if s["capacity"] == 1 or "Couples" not in s["name"]]
    return {"category": category, "date": date, "party_size": party_size, "slots": slots}


@mcp.tool
def book_pos_slot(slot_id: str, reservation_id: str, final_price: float, offer_id: str) -> dict[str, Any]:
    """Atomically lock the slot, post the folio charge and mark the offer ACCEPTED (idempotent by offer_id)."""
    with config.get_db(write=True) as db:
        offer = db.execute("SELECT * FROM offer_history WHERE offer_id=? AND reservation_id=?",
                           (offer_id, reservation_id)).fetchone()
        if not offer or offer["category"] == "room":
            return {"success": False, "reason": "no matching POS offer"}
        posted = db.execute("SELECT * FROM folio_ledger WHERE offer_id=?", (offer_id,)).fetchone()
        if posted:
            return {"success": True, "already_posted": True, "amount": posted["amount"],
                    "folio_entry_id": posted["entry_id"]}
        if offer["status"] != "SENT":
            return {"success": False, "reason": f"offer is {offer['status']}"}
        if abs(offer["final_price"] - final_price) > 0.005:
            return {"success": False, "reason": "price does not match the locked offer"}
        slot = db.execute("SELECT * FROM pos_slots WHERE slot_id=?", (slot_id,)).fetchone()
        if not slot or slot["name"] != offer["offer_name"]:
            return {"success": False, "reason": "slot does not match the offer"}
        locked = db.execute("UPDATE pos_slots SET status='booked', reservation_id=? "
                            "WHERE slot_id=? AND status='open'", (reservation_id, slot_id))
        if locked.rowcount != 1:
            return {"success": False, "reason": "slot already booked"}
        label = f"{slot['name']} on {slot['slot_date']} at {slot['start_time']}"
        cur = db.execute("INSERT INTO folio_ledger (reservation_id,offer_id,description,category,amount,"
                         "marginal_cost,posted_at) VALUES (?,?,?,?,?,?,?)",
                         (reservation_id, offer_id, label, slot["category"], offer["final_price"],
                          offer["marginal_cost"], config.utc_now()))
        db.execute("UPDATE offer_history SET status='ACCEPTED', responded_at=? WHERE offer_id=?",
                   (config.utc_now(), offer_id))
        if slot["category"] == "late_checkout":
            db.execute("UPDATE reservations SET late_checkout='4:00 PM' WHERE reservation_id=?", (reservation_id,))
    log.info("booked %s for %s", slot_id, reservation_id)
    return {"success": True, "already_posted": False, "amount": offer["final_price"], "booking": label,
            "folio_entry_id": cur.lastrowid}


if __name__ == "__main__":
    log.info("POS/Spa MCP server starting")
    mcp.run(show_banner=False)
