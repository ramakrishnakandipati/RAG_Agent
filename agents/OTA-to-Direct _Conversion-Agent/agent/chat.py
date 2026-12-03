"""Chat layer over the agent: understand a request, build the webhook from real data, report status.

The LLM only classifies the request. IDs are taken from the user's text (never from the model), status text is
built from the run state, and offer choice / guardrails / holdout stay inside the graph.
"""
from __future__ import annotations
import json, re
from typing import Literal, Optional
from pydantic import BaseModel
from agent.llm_client import structured
from agent.scenarios import build_scenarios
from config.settings import get_settings

SCENARIO_WORDS = {"happy_path": r"happy[\s_-]*path", "parity_breach": r"parity", "ghost_holdout": r"hold[\s_-]*out|ghost",
                  "new_guest_wifi": r"wi[\s_-]*fi|new[\s_-]*guest", "post_stay_winback": r"win[\s_-]*back"}
WINDOW_WORDS = {"pre_arrival": r"pre[\s_-]*arrival", "on_property": r"on[\s_-]*property|in[\s_-]*house", "post_stay": r"post[\s_-]*stay|after (check[\s_-]*out|the stay)"}
HELP = ("I can run the six-stage agent and report on past runs. Try:\n"
        "- `Run the parity breach flow`\n- `Process booking B0000123 for post-stay`\n- `What happened to run <run id>?`\n- `Status of booking B0000123`\n\n"
        "Flows: happy path, parity breach, ghost holdout, new guest Wi-Fi, post-stay win-back. "
        "Offers, guardrails and the holdout are decided by the pipeline and cannot be changed from chat.")


class ChatIntent(BaseModel):
    action: Literal["run", "status", "help"]
    scenario_id: Optional[Literal["happy_path", "parity_breach", "ghost_holdout", "new_guest_wifi", "post_stay_winback"]] = None
    window: Optional[Literal["pre_arrival", "on_property", "post_stay"]] = None
    booking_id: Optional[str] = None
    run_id: Optional[str] = None


def _match(patterns: dict, text: str) -> str | None:
    return next((k for k, rx in patterns.items() if re.search(rx, text, re.I)), None)


def _keyword_intent(text: str) -> ChatIntent:
    scenario = _match(SCENARIO_WORDS, text)
    if re.search(r"\b(status|what happened|result|outcome|show)\b", text, re.I):
        action = "status"
    elif re.search(r"\b(run|process|execute|start|rerun|re-run|try|send)\b", text, re.I):
        action = "run"
    else:
        action = "help"
    return ChatIntent(action=action, scenario_id=scenario, window=_match(WINDOW_WORDS, text))


def parse_intent(text: str, context: dict | None = None) -> tuple[ChatIntent, dict]:
    """context: {booking_id, scenario_id, window, run_id} of the last target, used for follow-ups like 'run it again'."""
    context = context or {}
    system = ("Classify a hotel operator's message to a booking-conversion agent. action: 'run' = execute the pipeline for a booking or flow; "
              "'status' = ask about a run that already happened; 'help' = anything else. scenario_id only if a demo flow is named. "
              "window only if the message names a stay window. Use null when unsure. JSON only.")
    obj, meta = structured(system, text, ChatIntent, lambda: _keyword_intent(text), max_retries=1)
    booking = re.search(r"\bB\d{7}\b", text, re.I)
    run = re.search(r"\b(?=[0-9a-f]*\d)[0-9a-f]{12}\b", text, re.I)
    obj.booking_id = booking.group(0).upper() if booking else None
    obj.run_id = run.group(0).lower() if run else None
    obj.window = _match(WINDOW_WORDS, text) or obj.window
    refers_back = re.search(r"\b(it|again|same|that|rerun|re-run)\b", text, re.I)
    named = _match(SCENARIO_WORDS, text)          # on a follow-up, only a flow the user actually named counts
    obj.scenario_id = None if obj.booking_id else (named or (None if refers_back else obj.scenario_id))
    if obj.action == "run" and not (obj.booking_id or obj.scenario_id) and refers_back:
        obj.booking_id, obj.scenario_id = context.get("booking_id"), context.get("scenario_id")
        obj.window = obj.window or context.get("window")
    if obj.action == "status" and not (obj.run_id or obj.booking_id):
        obj.run_id = context.get("run_id")
    return obj, meta


def resolve_webhook(intent: ChatIntent) -> tuple[dict | None, str]:
    """Returns (webhook, description) or (None, reason nothing can be run)."""
    if intent.booking_id:
        from web_flask.app import _bookings, sample_webhook
        ids = _bookings().booking_id.tolist()
        if intent.booking_id not in ids:
            return None, f"Booking `{intent.booking_id}` is not in the dataset, so nothing was run."
        wh = sample_webhook(ids.index(intent.booking_id), intent.window or "pre_arrival"); label = "Booking"
    elif intent.scenario_id:
        sc = next(s for s in build_scenarios() if s["id"] == intent.scenario_id)
        wh = dict(sc["webhook"]); label = f"Flow *{sc['title']}*"
        if intent.window: wh["window"] = intent.window
    else:
        return None, "Which booking or flow should I run? For example `B0000123` or `parity breach`."
    return wh, (f"{label}: `{wh['booking_id']}`, {wh['first_name']} {wh['last_name']} via {wh['ota']}, {wh['los']} night(s) at ADR ${wh['adr']:.2f}, "
                f"window `{wh['window']}`, OTA rate ${wh['ota_public_rate']:.2f} / direct rate ${wh['direct_public_rate']:.2f}.")


def summarize(s: dict) -> str:
    """Deterministic status report from a final agent state."""
    wh, g, d, res = s.get("webhook") or {}, s.get("guardrail") or {}, s.get("dispatch") or {}, s.get("resolution") or {}
    gates = s.get("gates", [])
    verdict = "-" if not g else ("approved" if g.get("approved") else "blocked")
    if s.get("downgraded"): verdict += f" after downgrade (blocked by {', '.join(g.get('initial_blocking') or [])})"
    lines = [f"**Run `{s.get('run_id')}` {'failed' if s.get('error') else 'completed'}** for booking `{wh.get('booking_id')}`",
             f"- Identity: {res.get('method', '-')}",
             f"- Final offer: **{s.get('final_offer_id') or '-'}**",
             f"- Guardrails: {verdict}, retries {s.get('guardrail_retries', 0)}",
             f"- Dispatch: **{d.get('status', 'not reached')}**" + (f" via {d['channel']}" if d.get("channel") else "") + (" (ghost holdout)" if s.get("is_holdout") else ""),
             f"- Step gates: {sum(g_['passed'] for g_ in gates)}/{len(gates)} passed",
             f"- Strategy LLM: {s.get('llm_mode') or 'not called'}"]
    if s.get("error"): lines.append(f"- Error: {s['error']}")
    return "\n".join(lines)


def _log_rows(name: str) -> list[dict]:
    p = get_settings().out / "logs" / name
    if not p.exists(): return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def lookup_status(run_id: str | None = None, booking_id: str | None = None) -> str:
    """Latest logged decision matching the run ID, else the booking ID."""
    if not (run_id or booking_id):
        return "Tell me a run ID or booking ID, for example `status of booking B0000123`."
    key, val = ("run_id", run_id) if run_id else ("booking_id", booking_id)
    hits = [r for r in _log_rows("agent_decisions.jsonl") if r.get(key) == val]
    if not hits:
        return f"No logged run found for {key.replace('_', ' ')} `{val}`."
    r = hits[-1]
    gates = next((x["gates"] for x in reversed(_log_rows("step_gates.jsonl")) if x.get("run_id") == r["run_id"]), [])
    lines = [f"**Run `{r['run_id']}`** ({r.get('ts', '')[:19]} UTC) for booking `{r.get('booking_id')}`",
             f"- Window: {r.get('window')}",
             f"- Final offer: **{r.get('offer_id')}**" + (" (downgraded)" if r.get("downgraded") else ""),
             f"- Message sent: **{'yes' if r.get('treatment') else 'no'}**" + (" (ghost holdout)" if r.get("ghost_holdout") else ""),
             f"- Step gates: {sum(g['passed'] for g in gates)}/{len(gates)} passed",
             f"- Strategy LLM: {r.get('llm_mode') or 'not called'}"]
    if r.get("error"): lines.append(f"- Error: {r['error']}")
    if len(hits) > 1: lines.append(f"\n{len(hits)} runs match; showing the latest.")
    return "\n".join(lines)
