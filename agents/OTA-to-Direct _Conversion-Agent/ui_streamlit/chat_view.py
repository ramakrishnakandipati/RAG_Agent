"""Agent Chat tab: dialog -> confirm -> live six-stage run -> status reply."""
from __future__ import annotations
import streamlit as st
from agent import chat as C
from agent.graph import stream_agent
from ui_streamlit.flow_view import TITLES, render_run


def _say(role: str, text: str):
    st.session_state["chat_history"].append({"role": role, "content": text})


def _handle(text: str):
    ss = st.session_state
    _say("user", text); ss["chat_pending"] = None          # a new message replaces any unconfirmed run
    intent, meta = C.parse_intent(text, ss["chat_context"])
    note = "" if meta["mode"] == "live" else "\n\n_Local LLM unavailable: request read by keyword matching._"
    if intent.action == "run":
        wh, desc = C.resolve_webhook(intent)
        if wh is None:
            _say("assistant", desc + note); return
        ss["chat_pending"] = {"webhook": wh, "scenario_id": intent.scenario_id}
        _say("assistant", f"{desc}\n\nConfirm to run the pipeline. It writes to the outbox and audit logs.{note}")
    elif intent.action == "status":
        _say("assistant", C.lookup_status(intent.run_id, intent.booking_id) + note)
    else:
        _say("assistant", C.HELP + note)


def _confirm():
    st.session_state["chat_execute"], st.session_state["chat_pending"] = st.session_state.get("chat_pending"), None


def _cancel():
    st.session_state["chat_pending"] = None
    _say("assistant", "Cancelled. Nothing was run.")


def _clear():
    for k in ("chat_history", "chat_context", "chat_pending", "chat_execute", "chat_last_run"):
        st.session_state.pop(k, None)


def _execute(job: dict):
    wh = job["webhook"]
    with st.chat_message("assistant"):
        try:
            with st.status(f"Running agent for {wh['booking_id']}...", expanded=True) as box:
                final = None
                for kind, node, data in stream_agent(wh):
                    if kind == "final":
                        final = data; continue
                    for t in data.get("trace", []):
                        st.write(f"{'✅' if t['ok'] else '❌'} {TITLES[node]}: {t.get('summary') or data.get('error', '')}")
                box.update(label="Pipeline failed" if final.get("error") else "Pipeline finished", state="error" if final.get("error") else "complete")
        except Exception as e:  # score_guest errors are not converted to state.error by the graph
            _say("assistant", f"The run stopped with `{type(e).__name__}: {e}`.")
            st.error(st.session_state["chat_history"][-1]["content"])
            return
        reply = C.summarize(final); st.markdown(reply.replace("$", "\\$"))
    _say("assistant", reply)
    st.session_state["chat_last_run"] = final
    st.session_state["chat_context"] = {"booking_id": wh["booking_id"], "scenario_id": job["scenario_id"], "window": wh["window"], "run_id": final["run_id"]}


def render_chat():
    ss = st.session_state
    ss.setdefault("chat_history", []); ss.setdefault("chat_context", {}); ss.setdefault("chat_pending", None)
    st.caption("Ask the agent to process a booking or demo flow, or ask about a past run. Type `help` for examples.")
    log = st.container()
    actions = st.container()
    text = st.chat_input("e.g. Run the parity breach flow", key="chat_input")
    if text:
        with st.spinner("Reading your request..."):
            _handle(text)
    with log:
        for m in ss["chat_history"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"].replace("$", "\\$"))
        job = ss.pop("chat_execute", None)
        if job:
            _execute(job)
    with actions:
        if ss["chat_pending"]:
            a, b, _ = st.columns([1, 1, 6])
            a.button("Confirm run", type="primary", key="chat_confirm", on_click=_confirm)
            b.button("Cancel", key="chat_cancel", on_click=_cancel)
    if ss["chat_history"]:
        st.button("Clear chat", key="chat_clear", on_click=_clear)
    if ss.get("chat_last_run"):
        st.markdown("#### Latest run details")
        render_run(ss["chat_last_run"])
