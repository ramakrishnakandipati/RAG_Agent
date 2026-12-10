"""LangGraph state machine and the session layer used by the API and tests."""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents import config, context_agent, llm, merchandising_agent, negotiation_agent
from agents.state import ConciergeState
from mcp_servers import gateway, store

TRANSCRIPTS = config.LOG_DIR / "e2e_chat_transcripts.json"
log = config.get_logger("graph")


def _gateway_node(state: ConciergeState) -> ConciergeState:
    decision = gateway.dispatch(state["reservation_id"])
    return {"dispatch": decision, "status": decision["decision"]}


def _traced(name: str, node: Callable[[ConciergeState], ConciergeState]) -> Callable:
    def wrapper(state: ConciergeState) -> ConciergeState:
        started, first_call = time.perf_counter(), len(gateway.calls)
        first_llm, first_event = len(llm.calls), len(store.session_events)
        update = node(state)
        entry = {"node": name, "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                 "mcp_calls": gateway.calls[first_call:], "llm_calls": llm.calls[first_llm:],
                 "guardrail_events": store.session_events[first_event:], "output": dict(update)}
        return {**update, "trace": state.get("trace", []) + [entry]}
    return wrapper


def build_graph():
    graph = StateGraph(ConciergeState)
    graph.add_node("context_node", _traced("context_node", context_agent.run))
    graph.add_node("merchandising_node", _traced("merchandising_node", merchandising_agent.run))
    graph.add_node("gateway_node", _traced("gateway_node", _gateway_node))
    graph.add_node("negotiation_node", _traced("negotiation_node", negotiation_agent.run))
    graph.add_edge(START, "context_node")
    graph.add_edge("context_node", "merchandising_node")
    graph.add_conditional_edges("merchandising_node", lambda s: "gateway_node" if s.get("offer") else END,
                                ["gateway_node", END])
    graph.add_conditional_edges("gateway_node",
                                lambda s: END if s["status"] == "BLOCKED" else "negotiation_node",
                                ["negotiation_node", END])
    graph.add_conditional_edges("negotiation_node",
                                lambda s: "negotiation_node" if s["status"] == "NEGOTIATING" else END,
                                ["negotiation_node", END])
    return graph.compile(checkpointer=MemorySaver(), interrupt_before=["negotiation_node"])


class Concierge:
    """One conversation per reservation. A new trigger replaces the previous open offer."""

    def __init__(self) -> None:
        self.graph = build_graph()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()

    def trigger(self, reservation_id: str, weather: Optional[str] = None, occupancy_pct: Optional[float] = None,
                local_time: Optional[str] = None) -> dict[str, Any]:
        with self.lock:
            guest = store.get(reservation_id)
            if weather and weather != guest["weather"]:
                guest["previous_weather"], guest["weather"] = guest["weather"], weather
            if occupancy_pct is not None:
                guest["occupancy_pct"] = float(occupancy_pct)
            if local_time:
                guest["local_time"] = local_time
            thread = {"configurable": {"thread_id": f"{reservation_id}:{uuid.uuid4().hex[:8]}"}}
            started = time.perf_counter()
            state = self.graph.invoke({"reservation_id": reservation_id, "trace": [], "counter_rounds": 0,
                                       "pending_price": None, "charge_id": thread["configurable"]["thread_id"]},
                                      thread)
            session = self.sessions.setdefault(reservation_id, {"reservation_id": reservation_id, "messages": []})
            session.update(thread=thread, status=state.get("status", "NO_OFFER"),
                           total_latency_ms=round((time.perf_counter() - started) * 1000, 1))
            if state.get("offer") and session["status"] in ("SENT", "DEFERRED"):
                self._say(session, "concierge", state["offer"]["sms_copy"], session["status"],
                          images=state["offer"]["images"])
            return self.snapshot(reservation_id)

    def reply(self, reservation_id: str, message: str) -> dict[str, Any]:
        with self.lock:
            session = self.sessions.get(reservation_id)
            if not session or session["status"] not in ("SENT", "NEGOTIATING"):
                status = session["status"] if session else "NONE"
                raise ValueError(f"no delivered, open offer for {reservation_id} (status {status})")
            self.graph.update_state(session["thread"], {"inbound_message": message})
            state = self.graph.invoke(None, session["thread"])
            session["status"] = state["status"]
            self._say(session, "guest", message, "RECEIVED")
            self._say(session, "concierge", state["reply"]["text"], state["status"])
            return self.snapshot(reservation_id)

    def advance_clock(self, reservation_id: str, local_time: Optional[str] = None) -> dict[str, Any]:
        """Move the simulated clock and release a message held back by quiet hours."""
        with self.lock:
            guest = store.get(reservation_id)
            guest["local_time"] = local_time or config.RULES["guardrails"]["release_time"]
            session = self.sessions.get(reservation_id)
            if session and session["status"] == "DEFERRED":
                decision = gateway.dispatch(reservation_id)
                self.graph.update_state(session["thread"], {"dispatch": decision, "status": decision["decision"]},
                                        as_node="gateway_node")
                session["status"] = decision["decision"]
                for message in session["messages"]:
                    if message["status"] == "DEFERRED":
                        message.update(status=decision["decision"], delivered_at=guest["local_time"])
                self._save()
            return self.snapshot(reservation_id)

    def reset(self, reservation_id: Optional[str] = None) -> None:
        with self.lock:
            if reservation_id:
                store.reset_reservation(reservation_id)
                self.sessions.pop(reservation_id, None)
            else:
                store.reset()
                self.sessions.clear()

    def snapshot(self, reservation_id: str) -> dict[str, Any]:
        guest = store.get(reservation_id)
        session = self.sessions.get(reservation_id)
        values = self.graph.get_state(session["thread"]).values if session else {}
        return {"reservation": guest, "status": session["status"] if session else "NONE",
                "messages": session["messages"] if session else [],
                "offer": values.get("offer"), "context": values.get("context"),
                "perks_stripped": values.get("perks_stripped", []), "dispatch": values.get("dispatch"),
                "reply": values.get("reply"), "trace": values.get("trace", []),
                "total_latency_ms": session.get("total_latency_ms") if session else None,
                "guardrails": [r for r in store.audit_rows() if r["reservation_id"] == reservation_id][-20:]}

    def _say(self, session: dict, role: str, text: str, status: str, **extra: Any) -> None:
        guest = store.get(session["reservation_id"])
        session["messages"].append({"role": role, "text": text, "status": status,
                                    "local_time": guest["local_time"], "channel": guest["channel"], **extra})
        self._save()

    def _save(self) -> None:
        data = {"saved_at": datetime.now().isoformat(timespec="seconds"),
                "transcripts": {rid: {"status": s.get("status"), "messages": s["messages"]}
                                for rid, s in self.sessions.items()}}
        TRANSCRIPTS.write_text(json.dumps(data, indent=2), encoding="utf-8")
