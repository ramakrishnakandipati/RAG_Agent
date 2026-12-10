"""Tab 6: end-to-end example flows with metrics at every stage, plus overall metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd
import streamlit as st

from scripts.export_outputs import STAGE_LABELS, STAGES, flow_figures

Api = Callable[..., Any]


@dataclass(frozen=True)
class Example:
    key: str
    flow: str
    title: str
    phase: str  # pre_arrival | in_stay
    expected: str
    weather: str = "AUTO"
    event: str = "AUTO"
    replies: tuple[str, ...] = ()
    tiers: tuple[str, ...] = ()
    rooms: tuple[str, ...] = ()
    same_guest_as: str = ""


FLOWS = ["Pre-arrival flow", "In-stay flow", "Guardrail stops"]
EXAMPLES = [
    Example("PA-1", FLOWS[0], "Sunny forecast, guest accepts", "pre_arrival", "ACCEPTED", weather="SUNNY",
            replies=("YES, upgrade me!",), tiers=("Gold", "Silver", "Member")),
    Example("PA-2", FLOWS[0], "Rainy forecast, guest asks a question and then accepts", "pre_arrival", "ACCEPTED",
            weather="RAINY", replies=("What time does it start?", "YES")),
    Example("IS-1", FLOWS[1], "Housekeeping releases Suite 402, guest accepts", "in_stay", "ACCEPTED",
            event="ROOM_CLEAN", replies=("yes please",), rooms=("Standard King", "Garden Balcony")),
    Example("IS-2", FLOWS[1], "Afternoon rainstorm, guest declines", "in_stay", "DECLINED", weather="RAINY",
            event="RAIN_STORM", replies=("No thanks",)),
    Example("GR-1", FLOWS[2], "Second pre-arrival offer to the same guest is blocked", "pre_arrival", "BLOCKED",
            same_guest_as="PA-1"),
    Example("GR-2", FLOWS[2], "Platinum guest already has late checkout, nothing is sold", "in_stay", "NO_OFFER",
            event="LATE_CHECKOUT_SURPLUS", tiers=("Platinum",)),
]


def pick_guest(api: Api, example: Example) -> str:
    """First demo reservation of the right kind that has not had an offer yet."""
    status = "CONFIRMED" if example.phase == "pre_arrival" else "IN_HOUSE"
    for row in api("GET", f"/api/v1/reservations?status={status}")["reservations"]:
        if (row["offer_status"] is None and (not example.tiers or row["loyalty_tier"] in example.tiers)
                and (not example.rooms or row["room_type"] in example.rooms)):
            return row["reservation_id"]
    raise RuntimeError(f"{example.key}: no unused demo reservation left. Stop the API and run "
                       "python data/seed_generator.py --force")


def run_example(api: Api, example: Example, res_id: str, fallback: bool) -> dict[str, Any]:
    endpoint = "pre-arrival" if example.phase == "pre_arrival" else "in-stay"
    result = api("POST", f"/api/v1/triggers/{endpoint}", json={
        "reservation_id": res_id, "weather_override": example.weather, "event_type": example.event,
        "room_number": "402", "fallback_mode": fallback})
    conversation: list[tuple[str, str]] = []
    for message in example.replies:
        if result["status"] != "SENT":
            break
        result = api("POST", "/api/v1/webhooks/guest-reply",
                     json={"reservation_id": res_id, "message": message, "fallback_mode": fallback})
        conversation.append((message, result["outbound_reply"]))
    return {"example": example, "reservation_id": res_id, "status": result["status"], "result": result,
            "conversation": conversation}


def run_examples(api: Api, fallback: bool, progress: Callable[[int, Example], None] | None = None) -> list[dict]:
    results: list[dict[str, Any]] = []
    guests: dict[str, str] = {}
    for index, example in enumerate(EXAMPLES):
        if progress:
            progress(index, example)
        guests[example.key] = guests.get(example.same_guest_as) or pick_guest(api, example)
        results.append(run_example(api, example, guests[example.key], fallback))
    return results


def stage_metric(node: str, output: dict[str, Any]) -> list[str]:
    """The headline numbers of one traced stage."""
    if "error" in output:
        return [output["error"][:40]]
    if node == "gather_mcp_context":
        calls = {c["tool"]: c["result"] for c in output["mcp_calls"] if c["tool"] != "get_open_slots"}
        slots = sum(len(c["result"]["slots"]) for c in output["mcp_calls"] if c["tool"] == "get_open_slots")
        return [f"{len(output['mcp_calls'])} MCP calls",
                f"{len(calls['get_available_upgrades']['upgrades'])} upgrades, {slots} slot types",
                calls["get_stay_forecast"]["condition"]]
    if node == "contextual_pivot_and_ml_pricing":
        winner = output["winner"]
        head = [f"{len(output['ranking'])} priced, {len(output['suppressed'])} removed"]
        if not winner:
            return head + ["no eligible offer"]
        return head + [f"${winner['final_price']:.0f}, p={winner['propensity_at_price']:.0%}",
                       f"expected margin ${winner['expected_margin']:.2f}"]
    if node == "qwen_vl_visual_pitch":
        vlm = output["vlm"]
        tokens = vlm.get("prompt_tokens", 0) + vlm.get("completion_tokens", 0)
        return [f"{vlm['mode']} mode, {tokens} tokens", f"{len(output['output']['sms_copy'])} characters"]
    if node == "deterministic_guardrail_audit":
        passed = sum(c["passed"] for c in output["checks"])
        failed = [c["name"] for c in output["checks"] if not c["passed"]]
        return [f"{passed}/{len(output['checks'])} checks passed"] + failed[:2]
    if node == "dispatch_and_checkpoint":
        return ["offer saved", "waiting for reply"]
    if "receipt" in output:
        return [output["intent"], f"${output['receipt']['amount']:.0f} posted to folio"]
    return [output.get("intent", ""), "no charge"]


def flow_diagram(trace: list[dict[str, Any]]) -> str:
    """Graphviz DOT of the six stages: green ran, red stopped the flow, grey not reached."""
    by_node: dict[str, list[dict]] = {}
    for entry in trace:
        by_node.setdefault(entry["node"], []).append(entry)
    lines = ["digraph flow {", "rankdir=LR; nodesep=0.2; ranksep=0.25;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];']
    for index, node in enumerate(STAGES):
        entries = by_node.get(node, [])
        text = [STAGE_LABELS[node]]
        colour = "#eeeeee"
        if entries:
            last = entries[-1]
            total = sum(e["latency_ms"] for e in entries)
            text += [f"{total:,.0f} ms"] + stage_metric(node, last["output"])
            if len(entries) > 1:
                text.append(f"{len(entries)} replies handled")
            stopped = (last["status"] == "ERROR"
                       or (node == STAGES[1] and not last["output"].get("winner"))
                       or (node == STAGES[3] and not last["output"].get("passed")))
            colour = "#f8c9c4" if stopped else "#cdeccf"
        label = "\\n".join(t.replace('"', "'") for t in text if t)
        lines.append(f'n{index} [label="{label}", fillcolor="{colour}"];')
    lines += [f"n{i} -> n{i + 1};" for i in range(len(STAGES) - 1)]
    return "\n".join(lines + ["}"])


def show_example(run: dict[str, Any]) -> None:
    example, result = run["example"], run["result"]
    with st.container(border=True):
        mark = "✅" if run["status"] == example.expected else "⚠️"
        st.markdown(f"#### {example.key} · {example.title}")
        winner = result.get("winner")
        offer = f"{winner['offer_name']} at ${winner['final_price']:.0f}" if winner else "no offer"
        st.write(f"{mark} Guest `{run['reservation_id']}` · {offer} · outcome **{run['status']}** "
                 f"(expected {example.expected})")
        trace = result["trace"]
        st.graphviz_chart(flow_diagram(trace), width="stretch")
        st.dataframe(pd.DataFrame([{
            "stage": STAGE_LABELS[e["node"]], "status": e["status"], "latency ms": e["latency_ms"],
            "metrics": " · ".join(m for m in stage_metric(e["node"], e["output"]) if m)} for e in trace]),
            hide_index=True, width="stretch")
        if result.get("pitch"):
            st.info(f"📱 {result['pitch']['sms_copy']}")
        for message, answer in run["conversation"]:
            st.markdown(f"**Guest:** {message}  \n**Concierge:** {answer}")
        st.caption(f"Total processing time {sum(e['latency_ms'] for e in trace):,.0f} ms "
                   "(excludes the time spent waiting for the guest)")


def show_overall(api: Api) -> None:
    metrics = api("GET", "/api/v1/analytics/flows")
    overall = metrics["overall"]
    if not overall["runs"]:
        st.info("No executions yet. Run the example flows or any trigger.")
        return
    st.caption("Every live execution in this database, from all tabs. Seeded history is not included.")
    tiles = [("Runs", f"{overall['runs']}"), ("Offers dispatched", f"{overall['dispatched']}"),
             ("Accepted", f"{overall['accepted']}"), ("Conversion", f"{overall['conversion_rate']:.0%}"),
             ("Guardrail pass rate", f"{overall['guardrail_pass_rate']:.0%}"),
             ("Revenue", f"${overall['revenue']:,.0f}"), ("Net margin", f"{overall['net_margin_pct']:.0%}"),
             ("Avg processing / run", f"{overall['avg_processing_ms']:,.0f} ms"),
             ("Avg Qwen3-VL pitch", f"{overall['avg_vlm_ms']:,.0f} ms"),
             ("Qwen3-VL pitch tokens", f"{overall['vlm_tokens']:,}")]
    for start in (0, 5):
        for column, (label, value) in zip(st.columns(5), tiles[start:start + 5]):
            column.metric(label, value)
    st.dataframe(pd.DataFrame(metrics["stages"]).drop(columns="node"), hide_index=True, width="stretch")
    figures = flow_figures(metrics)
    left, right = st.columns(2)
    left.plotly_chart(figures["stage_latency"], width="stretch")
    right.plotly_chart(figures["run_outcomes"], width="stretch")


def render(api: Api, fallback: bool) -> None:
    st.markdown("Three flows, two examples each, run against the live API. Each stage box shows its measured "
                "metrics. Running them creates real offers and folio charges for unused demo guests.")
    if st.button("Run all example flows", type="primary"):
        bar = st.progress(0.0)
        st.session_state["examples"] = run_examples(
            api, fallback, lambda i, ex: bar.progress(i / len(EXAMPLES), f"Running {ex.key}: {ex.title}"))
        bar.progress(1.0, "Examples finished")
    runs = st.session_state.get("examples", [])
    views = st.tabs([*FLOWS, "Overall metrics"])
    for flow, view in zip(FLOWS, views):
        with view:
            selected = [r for r in runs if r["example"].flow == flow]
            if not selected:
                for example in (x for x in EXAMPLES if x.flow == flow):
                    st.markdown(f"- **{example.key}**: {example.title}")
                st.graphviz_chart(flow_diagram([]), width="stretch")
            for run in selected:
                show_example(run)
    with views[-1]:
        show_overall(api)
