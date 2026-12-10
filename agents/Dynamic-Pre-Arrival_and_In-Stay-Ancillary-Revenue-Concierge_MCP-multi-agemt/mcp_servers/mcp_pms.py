"""mcp-pms: guest profile, folio and room upgrades, with complimentary-perk deduplication."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastmcp import FastMCP  # noqa: E402

from agents import config  # noqa: E402
from mcp_servers import store  # noqa: E402

mcp = FastMCP("mcp-pms")


@mcp.tool
def get_guest_reservation(reservation_id: str) -> dict:
    """Return the reservation, loyalty tier, rate code, weather context and folio."""
    return store.get(reservation_id)


@mcp.tool
def check_complimentary_perks(reservation_id: str, components: list[str]) -> dict:
    """Guardrail 1: remove items the guest already receives free through tier or rate code."""
    guest = store.get(reservation_id)
    perks = config.RULES["perks"]
    kept, stripped = [], []
    for component in components:
        sources = [f"{key}={guest[key]}" for key in ("loyalty_tier", "rate_code")
                   if component in perks[key].get(guest[key], [])]
        if sources:
            stripped.append(component)
            store.audit("PERK_DEDUPLICATED", reservation_id, "perk_deduplication",
                        f"{component} already included ({', '.join(sources)})")
        else:
            kept.append(component)
    return {"kept": kept, "stripped": stripped}


@mcp.tool
def get_available_upgrades(reservation_id: str) -> dict:
    """Sellable room upgrades and late checkout after the inventory buffer."""
    store.get(reservation_id)
    return {name: store.availability(name, reservation_id) for name in ("ocean_suite", "late_checkout")}


@mcp.tool
def post_folio_charge(reservation_id: str, charge_id: str, description: str, amount: float) -> dict:
    """Post a charge once; repeating the same charge_id changes nothing."""
    with store.lock:
        folio = store.get(reservation_id)["folio"]
        existing = next((line for line in folio if line["charge_id"] == charge_id), None)
        if existing:
            return {"posted": False, "duplicate": True, "line": existing}
        line = {"charge_id": charge_id, "description": description, "amount": round(float(amount), 2)}
        folio.append(line)
        return {"posted": True, "duplicate": False, "line": line}


@mcp.tool
def upgrade_room_assignment(reservation_id: str, new_room_type: str = "Ocean Suite") -> dict:
    """Move the guest to an upgraded room if sellable inventory allows."""
    result = store.book(reservation_id, "ocean_suite")
    if result["booked"]:
        store.get(reservation_id)["room_type"] = new_room_type
    return {**result, "room_type": store.get(reservation_id)["room_type"]}


if __name__ == "__main__":
    mcp.run(show_banner=False)
