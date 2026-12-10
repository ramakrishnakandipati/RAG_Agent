"""Seven-tab command center. Talks to the Flask API only."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

import flows_tab

API = os.getenv("ARC_API_URL", f"http://127.0.0.1:{os.getenv('ARC_API_PORT', '5000')}")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
WEATHER = ["sunny", "cloudy", "rain", "heavy_rain"]
OFFERS = ["ocean_suite_upgrade", "couples_spa_package", "chef_tasting_dinner", "late_checkout_4pm",
          "pool_cabana", "breakfast_buffet"]
ROOT = Path(__file__).resolve().parent.parent
FLOWS = {"flow1": ("RES-1001", "Can we do $115?"), "flow2": ("RES-1002", "YES")}

st.set_page_config(page_title="Ancillary Revenue Concierge", page_icon="🛎️", layout="wide")


def api(path: str, payload: dict | None = None) -> dict:
    method = requests.get if payload is None else requests.post
    kwargs = {} if payload is None else {"json": payload}
    response = method(f"{API}/api/v1/{path}", timeout=600, **kwargs)
    data = response.json()
    if response.status_code >= 400:
        raise RuntimeError(data.get("error", response.text))
    return data


def safely(action) -> None:
    try:
        action()
    except (RuntimeError, requests.RequestException) as exc:
        st.session_state["error"] = str(exc)


def run_flow(key: str) -> None:
    rid, message = FLOWS[key]

    def steps() -> None:
        api("demo/reset", {"reservation_id": rid})
        overrides = {"weather": "heavy_rain", "local_time": "14:00"} if key == "flow1" else {"local_time": "22:15"}
        result = api("trigger/evaluate", {"reservation_id": rid, **overrides})
        if result["status"] == "DEFERRED":
            api("demo/advance-clock", {"reservation_id": rid})
        api("chat/reply", {"reservation_id": rid, "message": message})

    st.session_state["guest"] = rid
    safely(steps)


def send_chat() -> None:
    text = st.session_state.get("chat_text")
    if text:
        safely(lambda: api("chat/reply", {"reservation_id": st.session_state["guest"], "message": text}))


def badges(rows: list[dict]) -> None:
    if not rows:
        st.caption("No guardrail events for this guest yet.")
    colors = {"PERK_DEDUPLICATED": "blue", "BUFFER_HOLDBACK": "violet", "QUIET_HOURS_DEFERRED": "orange"}
    seen: dict[str, str] = {}
    for row in rows:
        seen[f"{row['event']}|{row['detail']}"] = row["event"]
    for key, event in list(seen.items())[-8:]:
        st.markdown(f":{colors.get(event, 'red')}-badge[{event}] {key.split('|', 1)[1]}")


def figure_layout(fig: go.Figure, title: str, x: str, y: str) -> go.Figure:
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, template="plotly_white", height=380,
                      legend={"orientation": "h", "y": -0.25})
    return fig


try:
    health = api("health")
    guests = {g["reservation_id"]: g for g in api("reservations")["reservations"]}
except (RuntimeError, requests.RequestException) as exc:
    st.error(f"Flask API not reachable at {API}. Start it with `python api/app.py`. ({exc})")
    st.stop()


def guest_label(rid: str) -> str:
    g = guests[rid]
    return f"{rid} · {g['guest_name']} · {g['loyalty_tier']} · {g['rate_code']}"


st.title("🛎️ Ancillary Revenue Concierge")
online = health["llm"].get("online")
st.caption(f"{'🟢' if online else '🟠'} {health['llm']['model'] if online else 'Rule-based fallback (model offline)'}"
           f" · XGBoost trained on {', '.join(health['gpu']['training_devices']) or 'n/a'} · guest messaging is simulated")
if "error" in st.session_state:
    st.error(st.session_state.pop("error"))

tabs = st.tabs(["💬 Concierge Chat", "🎛️ Simulator", "🛡️ Guardrails", "🔍 Execution Trace",
                "📈 Pricing Lab", "📂 Outputs Gallery", "🔁 End-to-End Flows"])

with tabs[0]:
    left, right = st.columns(2)
    left.button("▶ Flow 1: Rainy pivot + counter-offer", on_click=run_flow, args=("flow1",), width="stretch")
    right.button("▶ Flow 2: Platinum dedup + quiet hours", on_click=run_flow, args=("flow2",), width="stretch")
    rid = st.selectbox("Guest", list(guests), format_func=guest_label, key="guest")
    snap = api(f"sessions/{rid}")
    chat, side = st.columns([3, 2])
    with chat:
        guest = snap["reservation"]
        st.caption(f"{guest['channel']} · local time {guest['local_time']} · {guest['weather'].replace('_', ' ')}"
                   f" · status **{snap['status']}**")
        if not snap["messages"]:
            st.info("No conversation yet. Run a flow above, or start one below.")
            st.button("Evaluate this guest", on_click=lambda: safely(
                lambda: api("trigger/evaluate", {"reservation_id": st.session_state["guest"]})))
        for message in snap["messages"]:
            with st.chat_message("user" if message["role"] == "guest" else "assistant"):
                st.text(message["text"])
                if message["status"] == "DEFERRED":
                    st.caption("⏸ Held for quiet hours, not yet delivered")
                elif message.get("delivered_at"):
                    st.caption(f"⏸ Held for quiet hours, delivered at {message['delivered_at']}")
        if snap["status"] == "DEFERRED":
            st.button("⏩ Advance clock to 08:05", on_click=lambda: safely(
                lambda: api("demo/advance-clock", {"reservation_id": st.session_state["guest"]})))
        st.chat_input("Reply as the guest, e.g. Would you take $85?", key="chat_text", on_submit=send_chat,
                      disabled=snap["status"] not in ("SENT", "NEGOTIATING"))
    with side:
        st.subheader("PMS folio")
        st.write(f"Room: **{snap['reservation']['room_type']}**")
        if snap["reservation"]["folio"]:
            st.dataframe(pd.DataFrame(snap["reservation"]["folio"])[["description", "amount"]],
                         hide_index=True, width="stretch")
        else:
            st.caption("No ancillary charges.")
        if offer := snap["offer"]:
            st.subheader("Property cards in this pitch")
            for column, image in zip(st.columns(len(offer["images"])), offer["images"]):
                column.image(str(ROOT / image), width="stretch")
            st.caption(f"${offer['price']:.0f} · floor ${offer['floor_price']:.0f} · copy by {offer['copy_source']}")
        st.subheader("Guardrails")
        badges(snap["guardrails"])
        calls = [c for node in snap["trace"] for c in node["mcp_calls"]]
        with st.expander(f"MCP tool calls ({len(calls)})"):
            if calls:
                st.dataframe(pd.DataFrame(calls)[["server", "tool", "latency_ms"]], hide_index=True, width="stretch")

with tabs[1]:
    st.subheader("Trigger the agents with your own conditions")
    sim_rid = st.selectbox("Guest", list(guests), format_func=guest_label, key="sim_guest")
    c1, c2, c3 = st.columns(3)
    weather = c1.selectbox("Weather", WEATHER, index=3)
    occupancy = c2.slider("Occupancy %", 0, 100, 72)
    clock = c3.text_input("Property local time (HH:MM)", "14:00")
    if st.button("Run agents", type="primary"):
        with st.spinner("Running context, merchandising and gateway..."):
            safely(lambda: st.session_state.update(sim=api("trigger/evaluate", {
                "reservation_id": sim_rid, "weather": weather, "occupancy_pct": occupancy, "local_time": clock})))
        if "error" in st.session_state:
            st.error(st.session_state.pop("error"))
    if sim := st.session_state.get("sim"):
        st.write(f"**Outcome: {sim['status']}** in {sim['total_latency_ms'] / 1000:.1f} s")
        for step, node in enumerate(sim["trace"], 1):
            st.markdown(f"**{step}. {node['node']}** · {node['latency_ms']:.0f} ms · {len(node['mcp_calls'])} MCP calls")
        if sim["offer"]:
            st.info(sim["offer"]["sms_copy"])
        elif sim["status"] == "NO_OFFER":
            st.warning("No eligible, in-stock bundle for these conditions.")
        badges(sim["guardrails"])

with tabs[2]:
    records = api("guardrails/audit?limit=2000")["records"]
    counts = pd.Series([r["event"] for r in records], dtype="object").value_counts()
    names = ["PERK_DEDUPLICATED", "BUFFER_HOLDBACK", "QUIET_HOURS_DEFERRED", "FATIGUE_CAP_BLOCKED"]
    for column, name in zip(st.columns(4), names):
        column.metric(name.replace("_", " ").title(), int(counts.get(name, 0)))
    st.subheader("Sellable inventory after the 10% buffer")
    st.dataframe(pd.DataFrame(api("inventory")["inventory"]), hide_index=True, width="stretch")
    st.subheader("Audit log")
    if records:
        st.dataframe(pd.DataFrame(records[::-1]), hide_index=True, width="stretch")
    else:
        st.caption("No events yet.")

with tabs[3]:
    trace_rid = st.selectbox("Guest", list(guests), format_func=guest_label, key="trace_guest")
    trace = api(f"sessions/{trace_rid}")
    if not trace["trace"]:
        st.info("No run for this guest yet.")
    else:
        nodes = pd.DataFrame([{"node": n["node"], "latency_ms": n["latency_ms"]} for n in trace["trace"]])
        st.dataframe(nodes, hide_index=True, width="stretch")
        if offer := trace["offer"]:
            st.subheader("Visual inspection")
            st.write(offer["visual_observations"])
            st.write("**Selling points:** " + "; ".join(offer["selling_points"]))
            st.caption(f"Engine: {offer['engine']} · {offer['llm_latency_ms']:.0f} ms · {offer['rationale']}")
        for step, node in enumerate(trace["trace"], 1):
            with st.expander(f"{step}. {node['node']} · {node['latency_ms']:.0f} ms"):
                st.json({"output": node["output"], "mcp_calls": node["mcp_calls"]}, expanded=1)

with tabs[4]:
    controls, charts = st.columns([1, 3])
    with controls:
        chosen = st.multiselect("Bundle", OFFERS[:5], default=["couples_spa_package", "ocean_suite_upgrade"])
        profile = {
            "loyalty_tier": st.selectbox("Loyalty tier", ["Silver", "Gold", "Platinum", "Diamond"]),
            "rate_code": st.selectbox("Rate code", ["BAR", "BB_INCL", "EXEC_CLUB"]),
            "weather": st.selectbox("Forecast", WEATHER, index=3),
            "occupancy_pct": st.slider("Occupancy", 35, 98, 72),
            "party_size": st.slider("Party size", 1, 4, 2),
            "past_spend": st.slider("Past spend ($)", 0, 2000, 420, step=20)}
    with charts:
        if not chosen:
            st.info("Pick at least one offer.")
        else:
            result = api("pricing/curve", {"profile": profile, "components": chosen})
            curve = pd.DataFrame(result["curve"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Recommended price", f"${result['price']:.0f}", f"{result['discount_pct']:.0%} off", "off")
            m2.metric("Margin floor", f"${result['floor_price']:.0f}")
            m3.metric("Acceptance probability", f"{result['probability']:.0%}")
            line = go.Figure(go.Scatter(x=curve["price"], y=curve["probability"], mode="lines+markers",
                                        line={"color": SERIES[0], "width": 2}, marker={"size": 8}, name="Propensity"))
            line.add_vline(x=result["floor_price"], line_dash="dash", line_color="#d03b3b",
                           annotation_text="margin floor")
            st.plotly_chart(figure_layout(line, "Acceptance probability by price", "Bundle price ($)",
                                          "Probability"), width="stretch")
            bar = go.Figure(go.Bar(x=[f"${p}" for p in curve["price"]], y=curve["expected_margin"],
                                   marker_color=[SERIES[0] if a else "#c3c7cf" for a in curve["allowed"]],
                                   text=[f"${v:.0f}" if a else "below floor" for v, a in
                                         zip(curve["expected_margin"], curve["allowed"])]))
            st.plotly_chart(figure_layout(bar, "Expected margin per offer sent", "Bundle price ($)",
                                          "Expected margin ($)"), width="stretch")

with tabs[5]:
    summary = api("outputs/summary")
    st.subheader("Model plots")
    columns = st.columns(2)
    for i, path in enumerate(summary["plots"]):
        columns[i % 2].image(path, caption=Path(path).name, width="stretch")
    st.subheader("Qwen3-VL chart audit")
    if audit := summary["vlm_chart_audit"]:
        st.dataframe(pd.DataFrame(audit["charts"]), hide_index=True, width="stretch")
    st.subheader("Interactive visualizations")
    for path in summary["visualizations"]:
        if path.endswith(("sankey.html", "breakdown.html")):
            st.caption(Path(path).name)
            components.html(Path(path).read_text(encoding="utf-8"), height=460, scrolling=True)
        elif path.endswith(".png"):
            st.image(path, caption=Path(path).name, width="stretch")
    st.subheader("Screenshots")
    columns = st.columns(2)
    for i, path in enumerate(summary["screenshots"]):
        columns[i % 2].image(path, caption=Path(path).name, width="stretch")
    st.subheader("Training metrics")
    st.json(summary["ml_metrics"] or {}, expanded=False)

with tabs[6]:
    flows_tab.render(api, safely)
