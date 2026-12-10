"""Tab 7: run the whole upsell flow by chat.

Lines starting with "/" are operator commands; any other text is the guest's SMS reply.
`handle` is free of Streamlit calls so it can be tested directly.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from ui.flows import flow_diagram, stage_metric
from scripts.export_outputs import STAGE_LABELS

Api = Callable[..., Any]
Message = dict[str, Any]

WEATHER = {"sunny": "SUNNY", "rainy": "RAINY", "conference": "CONFERENCE_PEAK", "auto": "AUTO"}
EVENTS = {"clean": ("ROOM_CLEAN", "AUTO"), "rain": ("RAIN_STORM", "RAINY"),
          "late": ("LATE_CHECKOUT_SURPLUS", "AUTO"), "auto": ("AUTO", "AUTO")}

HELP = """**The flow:** pick a guest → send an offer → reply as the guest → check the folio and metrics.

| Command | What it does |
|---|---|
| `/guests` | list arriving and in-house guests without an offer yet |
| `/guest RES-10001` | select a guest and show loyalty perks |
| `/prearrival` `sunny` `rainy` `conference` | run the T-48h flow (stages 1-5) |
| `/instay` `clean` `rain` `late` | fire an in-stay event |
| `/folio` | charges posted for the selected guest |
| `/trace` | stage-by-stage metrics of the latest offer |
| `/metrics` | overall metrics |
| `/clear` | clear this chat |

Anything **without** a `/` is sent as the guest's SMS: try `What time does it start?` then `YES`, or `No thanks`."""


def reply_message(text: str, **extra: Any) -> Message:
    return {"role": "assistant", "text": text, **extra}


def guest_summary(api: Api, res_id: str) -> Message:
    detail = api("GET", f"/api/v1/reservations/{res_id}")
    res = detail["reservation"]
    perks = ", ".join(p["label"] for p in detail["perks"]) or "none"
    next_step = "`/prearrival sunny`" if res["status"] == "CONFIRMED" else "`/instay clean`"
    return reply_message(
        f"Selected **{res_id}** · {res['guest_name']} · {res['loyalty_tier']} · {res['room_type']} "
        f"(room {res['room_number']}) · {res['status']} · {res['nights']} nights from {res['check_in']}\n\n"
        f"Free perks, never re-sold: {perks}\n\nNext: {next_step}")


def list_guests(api: Api) -> Message:
    rows = []
    for status in ("CONFIRMED", "IN_HOUSE"):
        guests = api("GET", f"/api/v1/reservations?status={status}")["reservations"]
        rows += [{"reservation": g["reservation_id"], "guest": g["guest_name"], "tier": g["loyalty_tier"],
                  "room": g["room_type"], "status": g["status"]}
                 for g in guests if g["offer_status"] is None][:5]
    return reply_message("Guests without an offer yet. Select one with `/guest <id>`.", table=rows)


def trace_message(trace: list[dict[str, Any]], title: str) -> Message:
    rows = [{"stage": STAGE_LABELS[e["node"]], "status": e["status"], "ms": e["latency_ms"],
             "metrics": " · ".join(m for m in stage_metric(e["node"], e["output"]) if m)} for e in trace]
    return reply_message(title, table=rows, dot=flow_diagram(trace))


def offer_messages(result: dict[str, Any]) -> list[Message]:
    status = result["status"]
    if status == "NO_OFFER":
        reasons = sorted({s["reason"] for s in result.get("suppressed") or []})
        return [reply_message(f"**No offer.** Everything was removed: {', '.join(reasons) or 'nothing available'}."),
                trace_message(result["trace"], "Where the flow stopped:")]
    if status == "BLOCKED":
        failed = [f"{c['name']}: {c['detail']}" for c in result["audit"]["checks"] if not c["passed"]]
        return [reply_message(f"**Blocked by the guardrail.** {'; '.join(failed)}"),
                trace_message(result["trace"], "Where the flow stopped:")]
    winner, pitch = result["winner"], result["pitch"]
    mode = (result.get("vlm_meta") or {}).get("mode")
    note = "\n\n⚠️ Fallback mode: template text, the image was not inspected." if mode == "fallback" else ""
    return [
        trace_message(result["trace"], f"**Offer dispatched:** {winner['offer_name']} at "
                      f"${winner['final_price']:.0f} (propensity {winner['propensity_at_price']:.0%}). "
                      "The flow is now paused, waiting for the guest."),
        reply_message(f"📱 **SMS to guest**\n\n> {pitch['sms_copy']}\n\n"
                      f"*Seen in the image:* {pitch['visual_observations']}{note}\n\n"
                      "Reply as the guest, for example `YES`, `No thanks` or a question.",
                      image=Path(winner["image_path"]).name),
    ]


def guest_reply(api: Api, res_id: str, message: str, fallback: bool) -> list[Message]:
    if not api("GET", f"/api/v1/reservations/{res_id}")["pending_offer_id"]:
        return [reply_message("No offer is waiting for a reply. Send one with `/prearrival` or `/instay`.")]
    result = api("POST", "/api/v1/webhooks/guest-reply",
                 json={"reservation_id": res_id, "message": message, "fallback_mode": fallback})
    messages = [reply_message(f"📱 **Concierge:** {result['outbound_reply']}\n\n"
                              f"Intent `{result['intent']}` · offer status **{result['status']}**")]
    if result["receipt"]:
        messages.append(folio_message(api, res_id))
    if result["status"] != "SENT":
        messages.append(trace_message(result["trace"], "Flow complete, all stages:"))
    return messages


def folio_message(api: Api, res_id: str) -> Message:
    detail = api("GET", f"/api/v1/reservations/{res_id}")
    rows = [{"description": f["description"], "amount": f["amount"], "posted": f["posted_at"]}
            for f in detail["folio"]]
    return reply_message(f"**Folio for {res_id}:** total ${detail['folio_total']:,.2f}", table=rows)


def metrics_message(api: Api) -> Message:
    data = api("GET", "/api/v1/analytics/flows")
    overall = data["overall"]
    if not overall["runs"]:
        return reply_message("No executions yet.")
    return reply_message(
        f"**Overall:** {overall['runs']} runs · {overall['dispatched']} dispatched · {overall['accepted']} accepted · "
        f"conversion {overall['conversion_rate']:.0%} · revenue ${overall['revenue']:,.0f} · net margin "
        f"{overall['net_margin_pct']:.0%} · guardrail pass {overall['guardrail_pass_rate']:.0%}",
        table=[{k: v for k, v in s.items() if k != "node"} for s in data["stages"]])


def handle(api: Api, session: dict[str, Any], text: str, fallback: bool) -> list[Message]:
    """Answer one chat line. `session` keeps the selected reservation."""
    text = text.strip()
    res_id = session.get("res_id")
    command, _, argument = text.lower().partition(" ")
    argument = argument.strip()
    try:
        selected = re.fullmatch(r"(?:/guest\s+)?(res-\d+)", text, re.I)
        if selected:
            wanted = selected.group(1).upper()
            message = guest_summary(api, wanted)
            session["res_id"] = wanted
            return [message]
        if command in ("/help", "help"):
            return [reply_message(HELP)]
        if command == "/guests":
            return [list_guests(api)]
        if command == "/metrics":
            return [metrics_message(api)]
        if not res_id:
            return [reply_message("Select a guest first: `/guests` lists them, then `/guest RES-10001`.")]
        if command in ("/prearrival", "/instay"):
            options = WEATHER if command == "/prearrival" else EVENTS
            if (argument or "auto") not in options:
                return [reply_message(f"Use `{command}` with one of: {', '.join(options)}.")]
            choice = options[argument or "auto"]
            event, weather = ("AUTO", choice) if command == "/prearrival" else choice
            endpoint = "pre-arrival" if command == "/prearrival" else "in-stay"
            return offer_messages(api("POST", f"/api/v1/triggers/{endpoint}", json={
                "reservation_id": res_id, "weather_override": weather, "event_type": event,
                "room_number": "402", "fallback_mode": fallback}))
        if command == "/folio":
            return [folio_message(api, res_id)]
        if command == "/trace":
            trace = api("GET", f"/api/v1/reservations/{res_id}")["trace"]
            if not trace:
                return [reply_message("No execution for this guest yet.")]
            latest = trace[-1]["offer_id"]
            return [trace_message([t for t in trace if t["offer_id"] == latest], f"Latest execution {latest}:")]
        if text.startswith("/"):
            return [reply_message("Unknown command. Type `/help`.")]
        return guest_reply(api, res_id, text, fallback)
    except RuntimeError as exc:  # API errors: unknown guest, wrong phase, model offline
        return [reply_message(f"⚠️ {exc}")]


def suggestions(api: Api, session: dict[str, Any]) -> list[str]:
    """Buttons for the next sensible step in the flow."""
    res_id = session.get("res_id")
    if not res_id:
        return ["/help", "/guests", "/guest RES-10001", "/guest RES-10027"]
    detail = api("GET", f"/api/v1/reservations/{res_id}")
    if detail["pending_offer_id"]:
        return ["What time does it start?", "YES", "No thanks", "/trace"]
    arriving = detail["reservation"]["status"] == "CONFIRMED"
    phase = "pre_arrival" if arriving else "in_stay"
    if any(o["phase"] == phase and o["status"] != "BLOCKED" for o in detail["offers"]):
        return ["/folio", "/trace", "/metrics", "/guests"]  # one offer per phase: do not suggest another
    send = ["/prearrival sunny", "/prearrival rainy"] if arriving else ["/instay clean", "/instay rain"]
    return send + ["/folio", "/guests"]


def render(api: Api, fallback: bool, image: Callable[[str], bytes]) -> None:
    history: list[Message] = st.session_state.setdefault("chat_history", [reply_message(HELP)])
    session: dict[str, Any] = st.session_state.setdefault("chat_session", {})
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["text"].replace("$", "\\$"))
            if message.get("image"):
                st.image(image(message["image"]), width=420)
            if message.get("dot"):
                st.graphviz_chart(message["dot"], width="stretch")
            if message.get("table"):
                st.dataframe(pd.DataFrame(message["table"]), hide_index=True, width="stretch")

    chosen = None
    options = suggestions(api, session)
    for column, option in zip(st.columns(len(options)), options):
        if column.button(option, key=f"chat_{option}", width="stretch"):
            chosen = option
    typed = st.chat_input("Type /help, a command, or the guest's reply")
    line = typed or chosen
    if line:
        if line.strip().lower() == "/clear":
            history.clear()
            session.clear()
        else:
            history.append({"role": "user", "text": line})
            with st.spinner("Working..."):
                history.extend(handle(api, session, line, fallback))
        st.rerun()
