"""Streamlit command center. Talks to the system only through the Flask API.

    streamlit run ui/app.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402
from scripts.export_outputs import dashboard_figures, pricing_figure  # noqa: E402
from ui import chat, flows  # noqa: E402

log = config.setup_logger("ui", "ui.log")
API = os.environ.get("UPSELL_API_URL", config.API_URL).rstrip("/")

WEATHER = {"Auto": "AUTO", "Sunny 85°F": "SUNNY", "Rainy 61°F": "RAINY", "Conference peak": "CONFERENCE_PEAK"}
STEPS = [("gather_mcp_context", "MCP context gathering"), ("contextual_pivot_and_ml_pricing", "GPU ML scoring"),
         ("qwen_vl_visual_pitch", "Qwen3-VL visual inspection"), ("deterministic_guardrail_audit", "Guardrail audit"),
         ("dispatch_and_checkpoint", "Dispatch and checkpoint")]
EVENTS = {
    "Housekeeping marks Suite 402 clean": ("ROOM_CLEAN", "AUTO"),
    "Sudden afternoon rainstorm": ("RAIN_STORM", "RAINY"),
    "Late checkout inventory surplus (11:00 AM)": ("LATE_CHECKOUT_SURPLUS", "AUTO"),
}


class APIError(RuntimeError):
    pass


def api(method: str, path: str, timeout: float = 300, **kwargs: Any) -> Any:
    try:
        response = requests.request(method, f"{API}{path}", timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise APIError(f"Cannot reach the API at {API}. Start it with: python api/app.py ({type(exc).__name__})")
    try:
        payload = response.json()
    except ValueError:
        raise APIError(f"HTTP {response.status_code} with a non-JSON body")
    if not response.ok:
        log.warning("%s %s -> %s %s", method, path, response.status_code, payload.get("error"))
        raise APIError(payload.get("error", f"HTTP {response.status_code}"))
    return payload


@st.cache_data(ttl=3600, show_spinner=False)
def asset_bytes(name: str) -> bytes:
    response = requests.get(f"{API}/api/v1/assets/{name}", timeout=30)
    response.raise_for_status()
    return response.content


def run_flow(endpoint: str, body: dict) -> dict[str, Any]:
    """Start an async trigger and show each graph node as it completes."""
    job = api("POST", endpoint, json={**body, "async": True})
    shown: set[str] = set()
    with st.status("Running concierge flow...", expanded=True) as box:
        deadline = time.time() + 600
        while time.time() < deadline:
            poll = api("GET", f"/api/v1/jobs/{job['offer_id']}")
            for entry in poll["trace"]:
                if entry["node"] not in shown:
                    shown.add(entry["node"])
                    label = dict(STEPS).get(entry["node"], entry["node"])
                    st.write(f"✅ {label} ({entry['latency_ms']:.0f} ms)")
            if poll["state"] == "failed":
                box.update(label="Flow failed", state="error")
                raise APIError(poll["error"])
            if poll["state"] == "done":
                box.update(label=f"Flow finished: {poll['result']['status']}", state="complete")
                return poll["result"]
            time.sleep(0.4)
    raise APIError("the flow did not finish within 10 minutes")


def show_audit(audit: dict | None) -> None:
    for check in (audit or {}).get("checks", []):
        st.write(f"{'✅' if check['passed'] else '❌'} **{check['name']}**: {check['detail']}")


def sms_card(offer: dict[str, Any], observations: str, mode: str | None) -> None:
    phone, notes = st.columns([1, 1])
    with phone:
        with st.container(border=True):
            st.caption("📱 Resort Concierge · MMS")
            st.image(asset_bytes(Path(offer["image_path"]).name), width="stretch")
            st.info(offer["sms_copy"])
            st.caption(f"{len(offer['sms_copy'])} / {config.SMS_MAX_CHARS} characters")
    with notes:
        if mode == "fallback":
            st.warning("Fallback mode: this text is a template. The model did not inspect the image.")
        st.markdown("**Qwen3-VL visual grounding notes**")
        st.write(observations)


def show_result(result: dict[str, Any]) -> None:
    status, winner = result.get("status"), result.get("winner")
    if status == "NO_OFFER":
        st.info("No eligible offer: everything was suppressed or sold out.")
        st.dataframe(pd.DataFrame(result.get("suppressed") or []), hide_index=True)
    elif status == "BLOCKED":
        st.error("Dispatch blocked by the guardrail audit.")
        show_audit(result.get("audit"))
    elif winner and result.get("pitch"):
        st.subheader(winner["offer_name"])
        cols = st.columns(3)
        cols[0].metric("Locked price", f"${winner['final_price']:.0f}", f"-{winner['discount_pct']:.0%}",
                       delta_color="off")
        cols[1].metric("Propensity", f"{winner['propensity_at_price']:.0%}")
        cols[2].metric("Expected margin", f"${winner['expected_margin']:.2f}")
        sms_card({"image_path": winner["image_path"], "sms_copy": result["pitch"]["sms_copy"]},
                 result["pitch"]["visual_observations"], (result.get("vlm_meta") or {}).get("mode"))
        with st.expander("Guardrail audit"):
            show_audit(result.get("audit"))


def folio(detail: dict[str, Any]) -> None:
    st.markdown(f"**Live guest folio** · total **${detail['folio_total']:,.2f}**")
    if detail["folio"]:
        st.dataframe(pd.DataFrame(detail["folio"]), hide_index=True, width="stretch")
    else:
        st.caption("No charges yet.")


def reply_box(res_id: str, fallback: bool, key: str) -> None:
    detail = api("GET", f"/api/v1/reservations/{res_id}")
    if st.session_state.get(f"answer_{res_id}"):
        st.success(f"Concierge: {st.session_state[f'answer_{res_id}']}")
    if detail["pending_offer_id"]:
        st.markdown("**Guest reply**")
        message = None
        one, two = st.columns(2)
        if one.button("YES, upgrade me!", key=f"{key}_yes", width="stretch"):
            message = "YES, upgrade me!"
        if two.button("No thanks", key=f"{key}_no", width="stretch"):
            message = "No thanks"
        with st.form(f"{key}_form", clear_on_submit=True):
            custom = st.text_input("Custom reply")
            if st.form_submit_button("Send") and custom.strip():
                message = custom.strip()
        if message:
            with st.spinner("Resuming the paused thread..."):
                answer = api("POST", "/api/v1/webhooks/guest-reply",
                             json={"reservation_id": res_id, "message": message, "fallback_mode": fallback})
            st.session_state[f"answer_{res_id}"] = answer["outbound_reply"]
            st.rerun()
    folio(detail)


def pick_reservation(status: str, key: str) -> str | None:
    rows = api("GET", f"/api/v1/reservations?status={status}")["reservations"]
    if not rows:
        st.info(f"No {status} reservations.")
        return None
    labels = {r["reservation_id"]: f"{r['reservation_id']} · {r['guest_name']} · {r['loyalty_tier']} · "
                                   f"{r['room_type']} · offer: {r['offer_status'] or 'none'}" for r in rows}
    return st.selectbox("Reservation", list(labels), format_func=labels.get, key=key)


def guest_card(res_id: str) -> None:
    detail = api("GET", f"/api/v1/reservations/{res_id}")
    res = detail["reservation"]
    cols = st.columns(4)
    cols[0].metric("Loyalty", res["loyalty_tier"])
    cols[1].metric("Booked room", res["room_type"], f"room {res['room_number']}", delta_color="off")
    cols[2].metric("Stay", f"{res['nights']} nights", res["check_in"], delta_color="off")
    cols[3].metric("Rate code", res["rate_code"])
    perks = ", ".join(p["label"] for p in detail["perks"]) or "none"
    st.caption(f"Complimentary perks (never re-sold): {perks}")


# ---------------------------------------------------------------- tabs
def tab_simulator(fallback: bool) -> None:
    res_id = pick_reservation("CONFIRMED", "sim_res")
    if not res_id:
        return
    guest_card(res_id)
    weather = st.radio("Weather simulation", list(WEATHER)[:3], horizontal=True)
    if st.button("Trigger T-48h Pre-Arrival Concierge", type="primary"):
        st.session_state.pop(f"answer_{res_id}", None)
        st.session_state[f"sim_{res_id}"] = run_flow("/api/v1/triggers/pre-arrival", {
            "reservation_id": res_id, "weather_override": WEATHER[weather], "fallback_mode": fallback})
    if result := st.session_state.get(f"sim_{res_id}"):
        show_result(result)
    reply_box(res_id, fallback, "sim")


def tab_in_stay(fallback: bool) -> None:
    res_id = pick_reservation("IN_HOUSE", "stay_res")
    if not res_id:
        return
    guest_card(res_id)
    event_label = st.selectbox("Operational event", list(EVENTS))
    event, weather = EVENTS[event_label]
    if st.button("Fire event and run in-stay concierge", type="primary"):
        st.session_state.pop(f"answer_{res_id}", None)
        st.session_state[f"stay_{res_id}"] = run_flow("/api/v1/triggers/in-stay", {
            "reservation_id": res_id, "event_type": event, "weather_override": weather, "room_number": "402",
            "fallback_mode": fallback})
    if result := st.session_state.get(f"stay_{res_id}"):
        show_result(result)
    reply_box(res_id, fallback, "stay")


def tab_trace() -> None:
    res_id = pick_reservation("ACTIVE", "trace_res")
    if not res_id:
        return
    trace = api("GET", f"/api/v1/reservations/{res_id}")["trace"]
    if not trace:
        st.info("No executions yet. Run a flow in Tab 1 or 2.")
        return
    runs = list(dict.fromkeys(t["offer_id"] for t in trace))[::-1]
    run = st.selectbox("Execution", runs)
    for step, entry in enumerate((t for t in trace if t["offer_id"] == run), start=1):
        output = entry["output"]
        with st.expander(f"{step}. {entry['node']} · {entry['status']} · {entry['latency_ms']:.0f} ms"):
            if "checks" in output:
                show_audit(output)
            if vlm := output.get("vlm"):
                cols = st.columns(3)
                cols[0].metric("Qwen3-VL latency", f"{vlm.get('latency_ms', 0):.0f} ms")
                cols[1].metric("Prompt tokens", vlm.get("prompt_tokens", 0))
                cols[2].metric("Completion tokens", vlm.get("completion_tokens", 0))
                st.caption(f"Mode: {vlm['mode']}")
            for call in output.get("mcp_calls", []):
                st.markdown(f"**MCP `{call['server']}.{call['tool']}`** · {call['latency_ms']:.0f} ms")
                left, right = st.columns(2)
                left.json(call["args"], expanded=False)
                right.json(call["result"], expanded=False)
            st.markdown("**Node output**")
            st.json({k: v for k, v in output.items() if k != "mcp_calls"}, expanded=False)


def tab_pricing() -> None:
    left, right = st.columns([1, 2])
    with left:
        body = {
            "loyalty_tier": st.select_slider("Loyalty tier", config.LOYALTY_TIERS, value="Gold"),
            "category": st.selectbox("Category", config.CATEGORIES, index=3),
            "lead_time_days": st.slider("Lead time (days)", 0, 120, 7),
            "weather_match": st.toggle("Weather match", value=True),
            "base_price": float(st.slider("Base price ($)", 40, 900, 250)),
            "marginal_cost": float(st.slider("Marginal cost ($)", 0, 600, 60)),
        }
        export = st.button("Export to outputs/")
    result = api("POST", "/api/v1/ml/simulate-pricing", json={**body, "export": export})
    with right:
        optimal = result["optimal"]
        cols = st.columns(4)
        cols[0].metric("Propensity at rack", f"{result['propensity_at_rack']:.0%}")
        cols[1].metric("Margin floor", f"${result['margin_floor']:.0f}")
        if optimal["feasible"]:
            cols[2].metric("Optimal price", f"${optimal['final_price']:.0f}")
            cols[3].metric("Optimal discount", f"{optimal['discount_pct']:.0%}")
        else:
            st.error(f"No allowed price: {optimal['reason']}.")
        st.plotly_chart(pricing_figure(result), width="stretch")
        leads = pd.DataFrame(result["lead_time_curve"])
        st.plotly_chart(px.line(leads, x="lead_time_days", y="propensity", title="Propensity by lead time"),
                        width="stretch")
        st.caption(f"XGBoost device: {result['device']}. Trained on synthetic data.")
    if export:
        st.success("Saved:\n" + "\n".join(result.get("exported", [])))


def tab_revenue() -> None:
    source = st.radio("Data", ["all", "live", "seed"], horizontal=True,
                      format_func={"all": "All", "live": "Live only", "seed": "Seeded history"}.get)
    data = api("GET", f"/api/v1/analytics/summary?source={source}")
    if data["contains_synthetic_data"]:
        st.caption("Includes synthetic seeded history. Choose 'Live only' for offers made in this session's database.")
    cols = st.columns(4)
    cols[0].metric("Incremental ancillary revenue", f"${data['incremental_ancillary_revenue']:,.0f}")
    cols[1].metric("Offer acceptance rate", f"{data['conversion_rate']:.1%}")
    cols[2].metric("Net margin", f"{data['net_margin_pct']:.1%}")
    cols[3].metric("ADR lift / room night", f"${data['adr_lift']:.2f}")
    if not data["category_mix"]:
        st.info("No offers yet for this data selection.")
        return
    figures = dashboard_figures(data)
    left, right = st.columns(2)
    left.plotly_chart(figures["category_mix"], width="stretch")
    right.plotly_chart(figures["acceptance_by_category"], width="stretch")
    st.plotly_chart(figures["weather_pivot"], width="stretch")
    st.markdown("**Folio audit log** (latest 50)")
    st.dataframe(pd.DataFrame(data["folio_log"]), hide_index=True, width="stretch")
    if st.button("Export dashboard to outputs/visualizations"):
        files = api("POST", "/api/v1/analytics/export", json={"source": source})["files"]
        st.success("Saved:\n" + "\n".join(files))


def main() -> None:
    st.set_page_config(page_title="Upsell Concierge", page_icon="🛎️", layout="wide")
    st.title("🛎️ Pre-Arrival & In-Stay Upsell Concierge")
    try:
        health = api("GET", "/api/v1/health", timeout=330)
    except APIError as exc:
        st.error(str(exc))
        return
    with st.sidebar:
        st.header("System status")
        vlm = health["vlm"]
        st.write(f"{'🟢' if vlm['online'] else '🔴'} Qwen3-VL ({vlm['model']})")
        st.write(f"{'🟢' if health['database']['ok'] else '🔴'} SQLite")
        for name, server in health["mcp_servers"].items():
            st.write(f"{'🟢' if server['reachable'] else '🔴'} MCP {name}")
        st.write(f"{'🟢' if health['cuda_available'] else '🟡'} XGBoost "
                 f"{'CUDA' if health['cuda_available'] else 'CPU'}")
        fallback = st.toggle("Deterministic fallback mode",
                             value=health["fallback_default"] or not vlm["online"],
                             help="Skip the model and use labelled template text.")
        if not vlm["online"]:
            st.warning(f"Model server not available at {vlm['base_url']}.")

    names = ["1 · Concierge Simulator", "2 · In-Stay Triggers", "3 · Trace Inspector", "4 · Pricing Lab",
             "5 · Revenue Dashboard", "6 · End-to-End Flows", "7 · Chat"]
    views = [lambda: tab_simulator(fallback), lambda: tab_in_stay(fallback), tab_trace, tab_pricing, tab_revenue,
             lambda: flows.render(api, fallback), lambda: chat.render(api, fallback, asset_bytes)]
    for tab, view in zip(st.tabs(names), views):
        with tab:
            try:
                view()
            except (APIError, requests.RequestException) as exc:
                st.error(str(exc))


main()
