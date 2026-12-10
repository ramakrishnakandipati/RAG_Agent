"""Six-node LangGraph state machine with a deterministic audit and interrupt/resume.

    gather_mcp_context -> contextual_pivot_and_ml_pricing -> qwen_vl_visual_pitch
      -> deterministic_guardrail_audit -> dispatch_and_checkpoint (interrupt)
      -> parse_reply_and_fulfill            (INQUIRY loops back and waits again)

Checkpoint threads are keyed "<reservation_id>:<phase>".
"""
from __future__ import annotations

import json
import re
import sqlite3
import textwrap
import threading
import time
import uuid
from collections import defaultdict
from datetime import date
from typing import Any, Callable

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from PIL import Image, ImageDraw, ImageFont

import config
from agent.mcp_bridge import MCPBridge
from agent.state import AuditCheck, ConciergeState
from agent.vlm_client import VLMClient, VLMUnavailable, is_opt_out

log = config.setup_logger("agent", "api.log")

PHASES = ("pre_arrival", "in_stay")
EVENT_TYPES = ("AUTO", "ROOM_CLEAN", "RAIN_STORM", "LATE_CHECKOUT_SURPLUS")
RAINY_PICKS = ("Couples Hydrotherapy Spa Massage", "Chef's Tasting Dinner", "4 PM Late Checkout")
COUNTED_STATUSES = ("SENT", "ACCEPTED", "DECLINED", "EXPIRED")


class UnknownReservation(LookupError):
    pass


class NoPendingOffer(LookupError):
    pass


def add_trace(state: ConciergeState, node: str, status: str, output: dict[str, Any], latency_ms: float) -> None:
    with config.get_db(write=True) as db:
        db.execute("INSERT INTO execution_traces (reservation_id,thread_id,offer_id,phase,node,status,output_json,"
                   "latency_ms,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                   (state["reservation_id"], state["thread_id"], state["offer_id"], state["phase"], node, status,
                    json.dumps(output, default=str), latency_ms, config.utc_now()))
    config.append_jsonl("agent_traces.jsonl", {"reservation_id": state["reservation_id"],
                                              "offer_id": state["offer_id"], "node": node, "status": status,
                                              "latency_ms": latency_ms})


def pending_offer(reservation_id: str) -> dict[str, Any] | None:
    return config.query_one("SELECT * FROM offer_history WHERE reservation_id=? AND status='SENT' "
                            "ORDER BY created_at DESC, rowid DESC LIMIT 1", (reservation_id,))


def offers_used(reservation_id: str, phase: str, exclude_offer: str = "") -> int:
    marks = ",".join("?" * len(COUNTED_STATUSES))
    return config.query_one(
        f"SELECT COUNT(*) AS n FROM offer_history WHERE reservation_id=? AND phase=? AND offer_id<>? "
        f"AND source='live' AND status IN ({marks})",
        (reservation_id, phase, exclude_offer, *COUNTED_STATUSES))["n"]


def _insert_offer(state: ConciergeState, status: str) -> None:
    """Idempotent: a node re-run after resume must not create or reset the row."""
    winner, pitch = state["winner"], state.get("pitch") or {}
    with config.get_db(write=True) as db:
        db.execute(
            "INSERT OR IGNORE INTO offer_history (offer_id,reservation_id,phase,category,candidate_ref,offer_name,"
            "base_price,marginal_cost,final_price,discount_pct,propensity,expected_margin,pricing_token,sms_copy,"
            "visual_observations,image_path,status,weather_condition,vlm_mode,source,created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'live',?)",
            (state["offer_id"], state["reservation_id"], state["phase"], winner["category"], winner["candidate_ref"],
             winner["offer_name"], winner["rack_price"], winner["marginal_cost"], winner["final_price"],
             winner["discount_pct"], winner["propensity_at_price"], winner["expected_margin"],
             winner["pricing_token"], pitch.get("sms_copy"), pitch.get("visual_observations"), winner["image_path"],
             status, state["context"]["forecast"]["condition"], (state.get("vlm_meta") or {}).get("mode"),
             config.utc_now()))


def _set_offer_status(offer_id: str, status: str) -> None:
    with config.get_db(write=True) as db:
        db.execute("UPDATE offer_history SET status=?, responded_at=? WHERE offer_id=? AND status='SENT'",
                   (status, config.utc_now(), offer_id))


def render_mms_preview(offer_id: str, image_path: str, sms_copy: str) -> str:
    """Save a phone-style preview of the dispatched MMS to outputs/screens/."""
    width = 420
    lines = textwrap.wrap(sms_copy, 42)
    canvas = Image.new("RGB", (width, 380 + 24 * len(lines)), (238, 240, 244))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, width, 46], fill=(20, 32, 48))
    draw.text((16, 12), "Resort Concierge (MMS)", font=ImageFont.load_default(size=18), fill=(255, 255, 255))
    with Image.open(config.ROOT / image_path) as picture:
        picture = picture.convert("RGB")
        picture.thumbnail((width - 32, 260))
        canvas.paste(picture, (16, 60))
        top = 60 + picture.height + 12
    draw.rounded_rectangle([16, top, width - 16, top + 24 * len(lines) + 20], 14, fill=(255, 255, 255))
    for index, line in enumerate(lines):
        draw.text((28, top + 10 + 24 * index), line, font=ImageFont.load_default(size=16), fill=(20, 20, 20))
    path = config.SCREENS_DIR / f"mms_{offer_id}.png"
    canvas.save(path)
    return str(path)


class ConciergeEngine:
    """Owns the MCP bridge, VLM client, checkpointer and compiled graph."""

    def __init__(self, bridge: MCPBridge | None = None, vlm: VLMClient | None = None) -> None:
        config.ensure_dirs()
        self.bridge = bridge or MCPBridge()
        self.vlm = vlm or VLMClient()
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._conn = sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False, timeout=30)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = self._build()

    def close(self) -> None:
        self.bridge.close()
        self._conn.close()

    # ------------------------------------------------------------ graph
    def _build(self):
        graph = StateGraph(ConciergeState)
        nodes: list[tuple[str, Callable]] = [
            ("gather_mcp_context", self.gather_mcp_context),
            ("contextual_pivot_and_ml_pricing", self.contextual_pivot_and_ml_pricing),
            ("qwen_vl_visual_pitch", self.qwen_vl_visual_pitch),
            ("deterministic_guardrail_audit", self.deterministic_guardrail_audit),
            ("dispatch_and_checkpoint", self.dispatch_and_checkpoint),
            ("parse_reply_and_fulfill", self.parse_reply_and_fulfill),
        ]
        for name, function in nodes:
            graph.add_node(name, function if name == "dispatch_and_checkpoint" else self._traced(name, function))
        graph.add_edge(START, "gather_mcp_context")
        graph.add_edge("gather_mcp_context", "contextual_pivot_and_ml_pricing")
        graph.add_conditional_edges("contextual_pivot_and_ml_pricing",
                                    lambda s: "qwen_vl_visual_pitch" if s.get("winner") else END,
                                    ["qwen_vl_visual_pitch", END])
        graph.add_edge("qwen_vl_visual_pitch", "deterministic_guardrail_audit")
        graph.add_conditional_edges("deterministic_guardrail_audit",
                                    lambda s: "dispatch_and_checkpoint" if s["audit"]["passed"] else END,
                                    ["dispatch_and_checkpoint", END])
        graph.add_edge("dispatch_and_checkpoint", "parse_reply_and_fulfill")
        graph.add_conditional_edges("parse_reply_and_fulfill",
                                    lambda s: "dispatch_and_checkpoint" if s.get("status") == "SENT" else END,
                                    ["dispatch_and_checkpoint", END])
        return graph.compile(checkpointer=self.checkpointer)

    def _traced(self, name: str, function: Callable) -> Callable:
        def wrapper(state: ConciergeState) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                update, detail = function(state)
            except GraphBubbleUp:
                raise
            except Exception as exc:
                add_trace(state, name, "ERROR", {"error": f"{type(exc).__name__}: {exc}"},
                          round((time.perf_counter() - started) * 1000, 1))
                raise
            add_trace(state, name, "OK", detail, round((time.perf_counter() - started) * 1000, 1))
            return update

        return wrapper

    # ------------------------------------------------------------ node 1
    def gather_mcp_context(self, state: ConciergeState):
        first = self.bridge.call("pms", "get_reservation_context", reservation_id=state["reservation_id"])
        reservation = first["result"]
        if not reservation.get("found"):
            raise UnknownReservation(state["reservation_id"])
        check_in, check_out = reservation["check_in"], reservation["check_out"]
        today = date.today().isoformat()
        offer_day = max(today, check_in) if state["phase"] == "in_stay" else check_in
        stay = {"location": reservation["location"], "check_in": offer_day,
                "check_out": check_out if check_out > offer_day else offer_day}
        override = state.get("weather_override", "AUTO")
        if state.get("event_type") == "RAIN_STORM":
            override = "RAINY"
        calls: list[tuple[str, str, dict[str, Any]]] = [
            ("weather_events", "get_stay_forecast", {**stay, "override_mode": override}),
            ("weather_events", "get_local_events", stay),
            # In-stay upgrades cover only the nights still to come.
            ("pms", "get_available_upgrades", {"check_in": offer_day, "check_out": check_out,
                                               "current_tier": reservation["room_type"]}),
        ]
        for category in ("spa", "dining", "cabana", "late_checkout"):
            slot_day = check_out if category == "late_checkout" else offer_day
            calls.append(("pos_spa", "get_open_slots", {"category": category, "date": slot_day,
                                                        "party_size": reservation["party_size"]}))
        forecast, events, upgrades, *slot_calls = self.bridge.call_many(calls)
        context = {"reservation": reservation, "forecast": forecast["result"],
                   "events": events["result"]["events"], "upgrades": upgrades["result"]["upgrades"],
                   "slots": [slot for call in slot_calls for slot in call["result"]["slots"]]}
        return {"context": context}, {"mcp_calls": [first, forecast, events, upgrades, *slot_calls]}

    # ------------------------------------------------------------ node 2
    def contextual_pivot_and_ml_pricing(self, state: ConciergeState):
        context = state["context"]
        reservation, forecast = context["reservation"], context["forecast"]
        candidates = [{"category": "room", "candidate_ref": u["room_type"],
                       "offer_name": f"Upgrade to {u['room_type']}", "rack_price": u["rack_price"],
                       "marginal_cost": u["marginal_cost"], "image_path": u["image_path"],
                       "room_number": u["room_number"], "when": f"your {'remaining ' if state['phase'] == 'in_stay' else ''}{u['nights']} night(s)"}
                      for u in context["upgrades"]]
        candidates += [{"category": s["category"], "candidate_ref": s["slot_id"], "offer_name": s["name"],
                        "rack_price": s["rack_price"], "marginal_cost": s["marginal_cost"],
                        "image_path": s["image_path"], "when": f"{s['slot_date']} at {s['start_time']}"}
                       for s in context["slots"]]
        suppressed: list[dict[str, str]] = []

        def keep(predicate: Callable[[dict], bool], reason: str, soft: bool = False) -> None:
            nonlocal candidates
            kept = [c for c in candidates if predicate(c)]
            if soft and not kept:  # a preference, not a rule: do not empty the list
                return
            suppressed.extend({"offer": c["offer_name"], "reason": reason} for c in candidates if not predicate(c))
            candidates = kept

        perk_codes = {p["code"] for p in reservation["complimentary_perks"]}
        keep(lambda c: c["category"] not in perk_codes, "already included in loyalty tier")
        if reservation.get("late_checkout"):
            keep(lambda c: c["category"] != "late_checkout", "late checkout already booked")

        event = state.get("event_type", "AUTO")
        if event == "LATE_CHECKOUT_SURPLUS":
            keep(lambda c: c["category"] == "late_checkout", "event: late checkout surplus")
        elif event == "ROOM_CLEAN":
            released = state.get("released_room_type")
            keep(lambda c: c["category"] == "room" and (not released or c["candidate_ref"] == released),
                 "event: only the suite type released by housekeeping")

        if forecast["precip_prob"] >= 50:
            pivot = "RAINY: indoor spa, chef's dinner or late checkout"
            keep(lambda c: c["offer_name"] in RAINY_PICKS, "rain pivot", soft=event == "ROOM_CLEAN")
        elif forecast["condition"] == "SUNNY" and forecast["temp_f"] >= 78:
            pivot = "SUNNY: oceanfront upgrades and poolside cabanas"
            keep(lambda c: c["category"] == "cabana" or c["category"] == "room", "sunny pivot", soft=True)
        elif forecast["condition"] == "CONFERENCE_PEAK":
            pivot = "CONFERENCE_PEAK: dining and late checkout"
            keep(lambda c: c["category"] in ("dining", "late_checkout"), "conference pivot", soft=True)
        else:
            pivot = "NEUTRAL"

        calls: list[dict[str, Any]] = []
        priced: list[dict[str, Any]] = []
        if candidates:
            scoring = self.bridge.call("ml_pricing", "score_ancillary_propensity", guest_profile=reservation,
                                       candidates=candidates, weather=forecast)
            calls.append(scoring)
            offers = self.bridge.call_many([("ml_pricing", "calculate_dynamic_offer", {
                "base_price": c["rack_price"], "marginal_cost": c["marginal_cost"],
                "loyalty_tier": reservation["loyalty_tier"], "propensity_score": score["propensity"],
                "reservation_id": state["reservation_id"], "candidate_ref": c["candidate_ref"]})
                for c, score in zip(candidates, scoring["result"]["scores"])])
            calls.extend(offers)
            for candidate, score, offer in zip(candidates, scoring["result"]["scores"], offers):
                if offer["result"]["feasible"]:
                    priced.append({**candidate, **offer["result"], "propensity_at_rack": score["propensity"]})
                else:
                    suppressed.append({"offer": candidate["offer_name"], "reason": offer["result"]["reason"]})
        priced.sort(key=lambda c: c["expected_margin"], reverse=True)
        winner = priced[0] if priced else None
        update: dict[str, Any] = {"candidates": priced, "suppressed": suppressed, "winner": winner}
        if not winner:
            update["status"] = "NO_OFFER"
        return update, {"weather_pivot": pivot, "suppressed": suppressed, "winner": winner,
                        "ranking": [{k: c[k] for k in ("offer_name", "final_price", "discount_pct",
                                                       "propensity_at_price", "expected_margin")} for c in priced],
                        "mcp_calls": calls}

    # ------------------------------------------------------------ node 3
    def qwen_vl_visual_pitch(self, state: ConciergeState):
        pitch, meta = self.vlm.visual_pitch(state["winner"], state["context"], state["fallback_mode"])
        return ({"pitch": pitch.model_dump(), "vlm_meta": meta},
                {"image_path": state["winner"]["image_path"], "output": pitch.model_dump(), "vlm": meta})

    # ------------------------------------------------------------ node 4
    def deterministic_guardrail_audit(self, state: ConciergeState):
        winner, pitch = state["winner"], state["pitch"]
        reservation = state["context"]["reservation"]
        sms, price = pitch["sms_copy"], float(winner["final_price"])
        checks: list[AuditCheck] = []

        def check(name: str, passed: bool, detail: str) -> None:
            checks.append(AuditCheck(name=name, passed=bool(passed), detail=detail))

        amounts = [float(a.replace(",", "")) for a in re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)", sms)]
        amounts += [float(a.replace(",", "")) for a in
                    re.findall(r"(\d[\d,]*(?:\.\d+)?)\s?(?:dollars|USD)\b", sms, re.I)]
        check("price_match", amounts and all(abs(a - price) < 0.005 for a in amounts),
              f"locked ${price:.0f}, copy quotes {amounts or 'no price'}")
        percents = [float(p) for p in re.findall(r"(\d+(?:\.\d+)?)\s?%", sms)]
        check("no_unverified_discount", all(abs(p - winner["discount_pct"] * 100) < 0.5 for p in percents),
              f"percentages in copy: {percents}")
        token = config.verify_pricing_token(winner.get("pricing_token", ""))
        token_ok = bool(token) and (
            token["reservation_id"] == state["reservation_id"] and token["candidate_ref"] == winner["candidate_ref"]
            and token["final_price"] == price and token["marginal_cost"] == winner["marginal_cost"]
            and token["loyalty_tier"] == reservation["loyalty_tier"] and token["expires_at"] > time.time())
        check("pricing_token", token_ok, "HMAC valid and bound to this offer" if token_ok else "invalid or expired")
        floor = winner["marginal_cost"] + config.MIN_NET_MARGIN
        check("margin_floor", price >= floor, f"${price:.0f} >= floor ${floor:.0f}")
        check("max_discount", price >= winner["rack_price"] * (1 - config.MAX_DISCOUNT) - 0.005,
              f"discount {winner['discount_pct']:.0%} <= {config.MAX_DISCOUNT:.0%}")
        check("sms_length", len(sms) <= config.SMS_MAX_CHARS, f"{len(sms)} / {config.SMS_MAX_CHARS} characters")
        check("call_to_action", re.search(r"\bYES\b", sms, re.I), "copy asks the guest to reply YES")
        check("image_quality", pitch.get("image_quality_ok", False), "model accepted the image")
        used = offers_used(state["reservation_id"], state["phase"], state["offer_id"])
        check("frequency_cap", used < config.OFFER_CAP_PER_PHASE, f"{used} prior {state['phase']} offer(s)")
        check("sms_consent", not reservation.get("sms_opt_out"), "guest has not opted out")

        passed = all(c.passed for c in checks)
        audit = {"passed": passed, "checks": [c.model_dump() for c in checks]}
        config.append_jsonl("guardrail_audits.jsonl", {"reservation_id": state["reservation_id"],
                                                      "offer_id": state["offer_id"], **audit})
        update: dict[str, Any] = {"audit": audit}
        if not passed:
            update["status"] = "BLOCKED"
            _insert_offer({**state, "audit": audit}, "BLOCKED")
        return update, audit

    # ------------------------------------------------------------ node 5
    def dispatch_and_checkpoint(self, state: ConciergeState):
        started = time.perf_counter()
        first_dispatch = not config.query_one("SELECT 1 AS x FROM offer_history WHERE offer_id=?",
                                              (state["offer_id"],))
        _insert_offer(state, "SENT")
        if first_dispatch:
            preview = render_mms_preview(state["offer_id"], state["winner"]["image_path"], state["pitch"]["sms_copy"])
            add_trace(state, "dispatch_and_checkpoint", "PAUSED",
                      {"sms_copy": state["pitch"]["sms_copy"], "preview": preview,
                       "awaiting": "guest reply via /api/v1/webhooks/guest-reply"},
                      round((time.perf_counter() - started) * 1000, 1))
        # LangGraph re-runs this node from the top on resume, so everything above is idempotent.
        reply = interrupt({"offer_id": state["offer_id"], "sms_copy": state["pitch"]["sms_copy"]})
        return {"status": "SENT", "reply_message": reply["message"], "fallback_mode": reply["fallback_mode"]}

    # ------------------------------------------------------------ node 6
    def parse_reply_and_fulfill(self, state: ConciergeState):
        message, offer_id = state["reply_message"], state["offer_id"]
        offer = config.query_one("SELECT * FROM offer_history WHERE offer_id=?", (offer_id,))
        winner = state["winner"]
        offer["when"] = winner.get("when")
        detail: dict[str, Any] = {"guest_message": message}

        if is_opt_out(message):
            with config.get_db(write=True) as db:
                db.execute("UPDATE reservations SET sms_opt_out=1 WHERE reservation_id=?", (state["reservation_id"],))
            _set_offer_status(offer_id, "DECLINED")
            text = "You are unsubscribed and will not receive further offers."
            return ({"status": "OPTED_OUT", "intent": "DECLINE", "outbound_reply": text},
                    {**detail, "intent": "OPT_OUT"})

        parsed, meta = self.vlm.parse_reply(message, offer, state["fallback_mode"])
        detail.update(intent=parsed.intent, vlm=meta)

        if parsed.intent == "DECLINE":
            _set_offer_status(offer_id, "DECLINED")
            return ({"status": "DECLINED", "intent": "DECLINE",
                     "outbound_reply": "No problem at all. Enjoy your stay!"}, detail)
        if parsed.intent == "INQUIRY":
            text = parsed.reply_text or "The front desk will follow up shortly."
            return {"status": "SENT", "intent": "INQUIRY", "outbound_reply": text}, {**detail, "reply": text}

        # CONFIRM: check the locked price is still valid, then re-verify live inventory over MCP.
        calls: list[dict[str, Any]] = []
        token = config.verify_pricing_token(offer["pricing_token"])
        if not token or token["expires_at"] <= time.time():
            return self._expired(offer_id, "the offer has expired", detail, calls)
        reservation = self.bridge.call("pms", "get_reservation_context", reservation_id=state["reservation_id"])
        calls.append(reservation)
        res = reservation["result"]
        if winner["category"] == "room":
            first_night = max(res["check_in"], date.today().isoformat())
            live = self.bridge.call("pms", "get_available_upgrades", check_in=first_night,
                                    check_out=res["check_out"], current_tier=res["room_type"])
            calls.append(live)
            if not any(u["room_type"] == winner["candidate_ref"] for u in live["result"]["upgrades"]):
                return self._expired(offer_id, "that room type has just sold out", detail, calls)
            posting = self.bridge.call("pms", "post_folio_upgrade", reservation_id=state["reservation_id"],
                                       new_room_type=winner["candidate_ref"], addon_price=offer["final_price"],
                                       offer_id=offer_id)
        else:
            slot = config.query_one("SELECT slot_date FROM pos_slots WHERE slot_id=?", (winner["candidate_ref"],))
            live = self.bridge.call("pos_spa", "get_open_slots", category=winner["category"],
                                    date=slot["slot_date"], party_size=res["party_size"])
            calls.append(live)
            match = [s for s in live["result"]["slots"] if s["name"] == offer["offer_name"]]
            if not match:
                return self._expired(offer_id, "that time has just been booked", detail, calls)
            posting = self.bridge.call("pos_spa", "book_pos_slot", slot_id=match[0]["slot_id"],
                                       reservation_id=state["reservation_id"], final_price=offer["final_price"],
                                       offer_id=offer_id)
        calls.append(posting)
        result = posting["result"]
        if not result["success"]:
            return self._expired(offer_id, result["reason"], detail, calls)
        receipt = {"offer_id": offer_id, "item": offer["offer_name"], "amount": result["amount"],
                   "folio_entry_id": result["folio_entry_id"], "room_number": result.get("room_number"),
                   "booking": result.get("booking"), "posted_at": config.utc_now()}
        room = f" Your new room is {result['room_number']}." if result.get("room_number") else ""
        text = f"Confirmed! {offer['offer_name']} for ${result['amount']:.0f} has been added to your folio.{room}"
        return ({"status": "ACCEPTED", "intent": "CONFIRM", "receipt": receipt, "outbound_reply": text},
                {**detail, "receipt": receipt, "mcp_calls": calls})

    def _expired(self, offer_id: str, reason: str, detail: dict, calls: list):
        _set_offer_status(offer_id, "EXPIRED")
        text = f"So sorry, {reason}. You have not been charged."
        return ({"status": "EXPIRED", "intent": "CONFIRM", "outbound_reply": text},
                {**detail, "reason": reason, "mcp_calls": calls})

    # ------------------------------------------------------------ service API
    @staticmethod
    def new_offer_id() -> str:
        return f"OFF-{uuid.uuid4().hex[:12]}"

    def validate_trigger(self, reservation_id: str, phase: str, fallback_mode: bool) -> None:
        reservation = config.query_one("SELECT status FROM reservations WHERE reservation_id=?", (reservation_id,))
        if not reservation:
            raise UnknownReservation(reservation_id)
        allowed = ("CONFIRMED",) if phase == "pre_arrival" else ("IN_HOUSE",)
        if reservation["status"] not in allowed:
            raise ValueError(f"{phase} triggers need a {allowed[0]} reservation; this one is {reservation['status']}")
        if not fallback_mode and not self.vlm.health()["online"]:
            log.warning("VLM offline at %s", config.VLM_BASE_URL)
            raise VLMUnavailable(f"model '{config.VLM_MODEL}' is not available at {config.VLM_BASE_URL}; "
                                 "start the server or enable fallback mode")

    def trigger(self, reservation_id: str, phase: str = "pre_arrival", weather_override: str = "AUTO",
                event_type: str = "AUTO", fallback_mode: bool | None = None,
                offer_id: str | None = None, released_room_type: str = "") -> dict[str, Any]:
        if phase not in PHASES or event_type not in EVENT_TYPES:
            raise ValueError("unknown phase or event_type")
        fallback = config.VLM_FALLBACK_DEFAULT if fallback_mode is None else fallback_mode
        offer_id = offer_id or self.new_offer_id()
        with self._locks[reservation_id]:
            self.validate_trigger(reservation_id, phase, fallback)
            state: ConciergeState = {
                "reservation_id": reservation_id, "thread_id": f"{reservation_id}:{phase}", "offer_id": offer_id,
                "phase": phase, "weather_override": weather_override, "event_type": event_type, "released_room_type": released_room_type,
                "fallback_mode": fallback, "context": {}, "candidates": [], "suppressed": [], "winner": None,
                "pitch": None, "vlm_meta": None, "audit": None, "status": "", "reply_message": "", "intent": "",
                "outbound_reply": "", "receipt": None}
            used = offers_used(reservation_id, phase)
            if used >= config.OFFER_CAP_PER_PHASE:
                # Re-invoking would discard a paused thread, so stop before the graph runs.
                audit = {"passed": False, "checks": [{"name": "frequency_cap", "passed": False,
                                                      "detail": f"{used} prior {phase} offer(s)"}]}
                add_trace(state, "deterministic_guardrail_audit", "OK", audit, 0.0)
                config.append_jsonl("guardrail_audits.jsonl",
                                    {"reservation_id": reservation_id, "offer_id": offer_id, **audit})
                return {"offer_id": offer_id, "reservation_id": reservation_id, "status": "BLOCKED",
                        "audit": audit, "trace": self.traces(offer_id=offer_id)}
            self.graph.invoke(state, self._config(state["thread_id"]))
        return self.result(state["thread_id"])

    def reply(self, reservation_id: str, message: str, fallback_mode: bool | None = None) -> dict[str, Any]:
        fallback = config.VLM_FALLBACK_DEFAULT if fallback_mode is None else fallback_mode
        with self._locks[reservation_id]:
            offer = pending_offer(reservation_id)
            if not offer:
                raise NoPendingOffer(f"no offer is awaiting a reply for {reservation_id}")
            cfg = self._config(f"{reservation_id}:{offer['phase']}")
            snapshot = self.graph.get_state(cfg)
            if snapshot.values.get("offer_id") != offer["offer_id"] or not snapshot.next:
                raise NoPendingOffer(f"no resumable thread for offer {offer['offer_id']}")
            if any(task.interrupts for task in snapshot.tasks):
                self.graph.invoke(Command(resume={"message": message, "fallback_mode": fallback}), cfg)
            else:  # fulfilment failed part-way last time; retry it (postings are idempotent)
                self.graph.update_state(cfg, {"reply_message": message, "fallback_mode": fallback},
                                        as_node="dispatch_and_checkpoint")
                self.graph.invoke(None, cfg)
        return self.result(f"{reservation_id}:{offer['phase']}")

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def result(self, thread_id: str) -> dict[str, Any]:
        values = self.graph.get_state(self._config(thread_id)).values
        keys = ("offer_id", "reservation_id", "phase", "status", "winner", "pitch", "vlm_meta", "audit",
                "suppressed", "intent", "outbound_reply", "receipt")
        output = {key: values.get(key) for key in keys}
        output["forecast"] = (values.get("context") or {}).get("forecast")
        output["trace"] = self.traces(offer_id=values.get("offer_id"))
        # A paused node has not returned yet, so the offer record is the authority on status.
        row = config.query_one("SELECT status FROM offer_history WHERE offer_id=?", (values.get("offer_id"),))
        if row and values.get("status") != "OPTED_OUT":
            output["status"] = row["status"]
        return output

    @staticmethod
    def traces(reservation_id: str | None = None, offer_id: str | None = None) -> list[dict[str, Any]]:
        column, value = ("offer_id", offer_id) if offer_id else ("reservation_id", reservation_id)
        rows = config.query(f"SELECT * FROM execution_traces WHERE {column}=? ORDER BY id", (value,))
        for row in rows:
            row["output"] = json.loads(row.pop("output_json"))
        return rows
