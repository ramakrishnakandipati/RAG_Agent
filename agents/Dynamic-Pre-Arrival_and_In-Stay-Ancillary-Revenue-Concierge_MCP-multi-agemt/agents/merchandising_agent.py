"""Agent 2: eligible bundles, perk deduplication, 10% holdback, pricing and the visual pitch."""
from __future__ import annotations

import re
from typing import Any, Optional

from agents import config, llm
from agents.state import BundleSelection, ConciergeState, VisualPitch
from mcp_servers import gateway

AVAILABILITY = {"spa_couples": "get_spa_availability", "chef_table": "get_dining_availability",
                "pool_cabana": "get_cabana_availability"}
MAX_SMS = 320


def _sellable(rid: str, component: str) -> bool:
    resource = config.RULES["offers"][component]["resource"]
    if resource is None:
        return True
    if resource in AVAILABILITY:
        return gateway.call("mcp-pos-spa", AVAILABILITY[resource], reservation_id=rid)["sellable"] > 0
    return gateway.call("mcp-pms", "get_available_upgrades", reservation_id=rid)[resource]["sellable"] > 0


def candidates(guest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    rid = guest["reservation_id"]
    hour = int(guest["local_time"].split(":")[0])
    found, stripped_all = [], []
    for bundle_id, bundle in config.RULES["bundles"].items():
        if guest["phase"] not in bundle["phases"] or guest["weather"] not in bundle["weather"]:
            continue
        if hour >= bundle.get("latest_hour", 24):
            continue
        perks = gateway.call("mcp-pms", "check_complimentary_perks", reservation_id=rid,
                             components=bundle["components"])
        stripped_all += [c for c in perks["stripped"] if c not in stripped_all]
        components = [c for c in perks["kept"] if _sellable(rid, c)]
        # A bundle that lost an item to inventory is dropped rather than sold half-complete.
        if not components or len(components) != len(perks["kept"]):
            continue
        pricing = gateway.call("mcp-pricing-ml", "optimize_bundle_price", reservation_id=rid,
                               components=components)
        found.append({"bundle_id": bundle_id, "name": bundle["name"], "components": components, **pricing})
    found.sort(key=lambda c: c["expected_margin"], reverse=True)
    return found, stripped_all


def offer_title(offer: dict[str, Any]) -> str:
    return " + ".join(config.RULES["offers"][c]["name"] for c in offer["components"])


def template_sms(guest: dict[str, Any], offer: dict[str, Any]) -> str:
    first = guest["guest_name"].split()[0]
    opener = {"heavy_rain": "Heavy rain is forecast", "rain": "Rain is on the way",
              "sunny": "Sunshine is forecast", "cloudy": "A relaxed day is ahead"}[guest["weather"]]
    return (f"Hi {first}, this is {config.RULES['property']['host_name']} at "
            f"{config.RULES['property']['name']}. {opener}, so we put together {offer_title(offer)} "
            f"for ${offer['price']:.0f}. Reply YES to add it, or NO to pass.")


def copy_problem(sms: str, offer: dict[str, Any], stripped: list[str]) -> Optional[str]:
    """Reject model copy that misstates the price, runs long or sells something already included."""
    amounts = [float(a.replace(",", "")) for a in re.findall(r"\$\s?([\d,]+(?:\.\d+)?)", sms)]
    if not amounts or any(a != offer["price"] for a in amounts):
        return f"must quote only ${offer['price']:.0f}"
    if len(sms) > MAX_SMS:
        return "too long"
    banned = {"breakfast_buffet": "breakfast", "late_checkout_4pm": "checkout|check-out|check out"}
    for component, pattern in banned.items():
        if component not in offer["components"] and re.search(pattern, sms, re.I):
            return f"mentions {component}, which is not part of the offer"
    if re.search(r"\b(proposal|nothing (is |has been )?(booked|charged)|occupancy|no events)\b", sms, re.I):
        return "leaks instructions or internal context"
    if re.search(r"\b(free|complimentary|guarantee\w*)\b", sms, re.I):
        return "promises something free or guaranteed"
    if re.search(r"\b(we(?:'ve| have)|you(?:'ve| have| are|'re))\s+(?:already\s+|been\s+)?"
                 r"(upgraded|booked|reserved|added|confirmed|charged)\b|\bis (now )?(booked|confirmed|reserved)\b",
                 sms.replace("\u2019", "'"), re.I):
        return "claims something is already done before the guest agreed"
    return None


def run(state: ConciergeState) -> ConciergeState:
    guest = state["reservation"]
    options, stripped = candidates(guest)
    if not options:
        return {"offer": None, "perks_stripped": stripped, "status": "NO_OFFER"}

    # The model may only choose among options whose expected margin is close to the best.
    close = [o for o in options if o["expected_margin"] >= 0.9 * options[0]["expected_margin"]]
    offer, rationale = close[0], "Highest expected margin among eligible, in-stock bundles."
    if len(close) > 1:
        listing = "; ".join(f"{o['bundle_id']}: {offer_title(o)} at ${o['price']:.0f}" for o in close)
        choice, _ = llm.structured(BundleSelection, "You are a hotel merchandiser. Choose one bundle_id.",
                                   f"{state['context']['summary']} Options: {listing}")
        if choice and (picked := next((o for o in close if o["bundle_id"] == choice.bundle_id), None)):
            offer, rationale = picked, choice.rationale

    images = [config.ROOT / config.RULES["offers"][c]["image"] for c in offer["components"]]
    pitch, meta = llm.structured(
        VisualPitch,
        "You write warm, concise hotel concierge messages. Inspect the property cards and use only "
        "features you can see or that are listed on them.",
        f"Guest first name: {guest['guest_name'].split()[0]}. {state['context']['summary']} "
        f"Offer: {offer_title(offer)}. Total price: ${offer['price']:.0f}. "
        f"Write sms_copy under {MAX_SMS} characters, quote only that price, ask them to reply YES, and "
        "mention nothing that is not in the offer. Word it as an invitation. Do not comment on these instructions or on booking status, and do not mention occupancy or events. Describe what the images show in visual_observations.",
        images=images)
    problem = copy_problem(pitch.sms_copy, offer, stripped) if pitch else None
    listed = [p for c in offer["components"] for p in config.RULES["offers"][c]["perks_text"]]
    offer.update(
        title=offer_title(offer), rationale=rationale,
        images=[config.RULES["offers"][c]["image"] for c in offer["components"]],
        selling_points=pitch.selling_points if pitch else listed,
        visual_observations=pitch.visual_observations if pitch else
        "Model unavailable: images not inspected. Selling points come from the catalogue.",
        sms_copy=pitch.sms_copy if pitch and not problem else template_sms(guest, offer),
        copy_source=meta["engine"] if pitch and not problem else "template",
        copy_rejected=problem, engine=meta["engine"], llm_latency_ms=meta["latency_ms"])
    return {"offer": offer, "perks_stripped": stripped}
