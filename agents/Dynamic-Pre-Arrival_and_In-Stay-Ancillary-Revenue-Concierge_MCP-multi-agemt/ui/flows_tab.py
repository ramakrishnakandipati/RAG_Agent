"""Tab 7: end-to-end flows with metrics at every stage and overall. Reads the report from the API."""
from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE = "#257de0"
COLUMNS = ["examples", "passed", "offers_delivered", "accepted", "conversion_pct", "revenue", "margin",
           "discount_given", "avg_example_ms", "mcp_calls", "llm_calls", "llm_ms", "tokens", "guardrail_events"]
NODES = {"context_node": "1. Context", "merchandising_node": "2. Price + pitch", "gateway_node": "3. Gateway",
         "quiet_hours_release": "4. Release 08:05", "negotiation_node": "5. Negotiate"}
ENDINGS = {"pre_arrival": "Book + folio", "in_stay": "Book + folio", "guardrail": "Blocked: no message"}


def _diagram(report: dict, key: str) -> str:
    """Graphviz source for one flow, with that flow's measured numbers inside each stage."""
    stages = [s for e in report["examples"] if e["flow"] == key for s in e["stages"]]
    lines, previous = [], None
    for node, label in NODES.items():
        rows = [s for s in stages if s["node"] == node]
        if not rows:
            continue
        latency = sum(r["latency_ms"] for r in rows) / len(rows)
        text = (f"{label}\\n{len(rows)} runs, avg {latency:,.0f} ms\\n"
                f"{sum(r['mcp_calls'] for r in rows)} MCP, {sum(r['llm_calls'] for r in rows)} model calls\\n"
                f"{sum(len(r['guardrail_events']) for r in rows)} guardrail events")
        lines.append(f'{node} [label="{text}"];')
        if previous:
            lines.append(f"{previous} -> {node};")
        previous = node
    lines.append(f'end [label="{ENDINGS[key]}"]; {previous} -> end;')
    return ('digraph {rankdir=LR; node [shape=box, style=rounded, fontsize=11]; edge [fontsize=10]; '
            + " ".join(lines) + "}")


def _bar(labels: list, values: list, title: str, axis: str, text: list) -> go.Figure:
    figure = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=BLUE, text=text,
                              textposition="outside", cliponaxis=False))
    figure.update_layout(title=title, xaxis_title=axis, template="plotly_white",
                         height=130 + 45 * len(labels), margin={"l": 10, "r": 60, "t": 50, "b": 40})
    figure.update_yaxes(autorange="reversed", automargin=True)
    return figure


def _stage_table(stages: list[dict]) -> None:
    frame = pd.DataFrame(stages)
    frame["guardrail_events"] = frame["guardrail_events"].map(lambda e: ", ".join(sorted(set(e))) or "-")
    frame = frame[["stage", "result", "latency_ms", "mcp_calls", "llm_calls", "llm_ms", "tokens",
                   "guardrail_events"]]
    st.dataframe(frame, hide_index=True, width="stretch")


def _flow(report: dict, key: str) -> None:
    info = report["flows"][key]
    st.markdown(f"### {info['title']}")
    st.caption(info["description"])
    st.graphviz_chart(_diagram(report, key), width="stretch")
    for example in (e for e in report["examples"] if e["flow"] == key):
        m = example["metrics"]
        st.markdown(f"#### {example['id']} · {example['title']} — {example['guest']} ({example['reservation_id']})")
        tiles = st.columns(5)
        tiles[0].metric("Outcome", example["outcome"], "as expected" if example["passed"] else "unexpected",
                        "normal" if example["passed"] else "inverse", delta_arrow="off")
        tiles[1].metric("Revenue", f"${m['revenue']:.0f}")
        tiles[2].metric("Total time", f"{m['total_ms'] / 1000:.1f} s")
        tiles[3].metric("MCP / model calls", f"{m['mcp_calls']} / {m['llm_calls']}")
        tiles[4].metric("Guardrail events", m["guardrail_events"])
        for message in example["messages"]:
            who = "Guest" if message["role"] == "guest" else "Concierge"
            held = "  (held for quiet hours)" if message["status"] == "DEFERRED" else ""
            st.text(f"{message['local_time']}  {who}: {message['text']}{held}")
        if not example["messages"]:
            st.text("No message was sent to this guest.")
        _stage_table(example["stages"])


def _overall(report: dict) -> None:
    o = report["overall"]
    st.markdown("### Overall metrics")
    first = st.columns(4)
    first[0].metric("Examples as expected", f"{o['passed']} / {o['examples']}")
    first[1].metric("Offers delivered", o["offers_delivered"])
    first[2].metric("Accepted", o["accepted"], f"{o['conversion_pct']:.0f}% of delivered", "off", delta_arrow="off")
    first[3].metric("Guardrail events", int(o["guardrail_events"]))
    second = st.columns(4)
    second[0].metric("Revenue posted", f"${o['revenue']:.0f}")
    second[1].metric("Gross margin", f"${o['margin']:.0f}")
    second[2].metric("Discount given", f"${o['discount_given']:.0f}")
    second[3].metric("Average per example", f"{o['avg_example_ms'] / 1000:.1f} s")
    third = st.columns(4)
    third[0].metric("MCP tool calls", int(o["mcp_calls"]))
    third[1].metric("Model calls", int(o["llm_calls"]))
    third[2].metric("Model time", f"{o['llm_ms'] / 1000:.1f} s")
    third[3].metric("Tokens", f"{int(o['tokens']):,}")
    st.markdown("#### By flow")
    st.dataframe(pd.DataFrame(report["per_flow"])[["flow", *COLUMNS]], hide_index=True, width="stretch")
    st.markdown("#### By stage")
    stages = pd.DataFrame(report["per_stage"])[["stage", "runs", "avg_latency_ms", "max_latency_ms", "mcp_calls",
                                                 "llm_calls", "tokens", "guardrail_events"]]
    st.dataframe(stages, hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.plotly_chart(_bar(list(stages.stage), list(stages.avg_latency_ms), "Average latency per stage",
                           "Milliseconds", [f"{v:,.0f} ms" for v in stages.avg_latency_ms]), width="stretch")
    events = sorted(report["guardrails"].items(), key=lambda item: -item[1])
    right.plotly_chart(_bar([k for k, _ in events], [v for _, v in events], "Guardrail events by type",
                            "Events", [str(v) for _, v in events]), width="stretch")


def render(api: Callable, safely: Callable) -> None:
    st.caption("Six scripted examples, two per flow, run through the real graph, MCP servers and guardrails. "
               "Replies are scripted, so conversion and revenue are not a forecast.")
    if st.button("▶ Run all end-to-end flows (resets demo state)", type="primary"):
        with st.spinner("Running six examples..."):
            safely(lambda: api("flows/run", {}))
        st.rerun()   # the other tabs must reflect the reset state
    report = api("flows")["report"]
    if not report:
        st.info("No flow run yet.")
        return
    st.caption(f"Last run {report['generated_at']} · engine: {report['engine']}")
    views = st.tabs(["Pre-arrival flow", "In-stay flow", "Guardrail flow", "Overall metrics"])
    # Fixed order: the API's JSON sorts keys alphabetically.
    for view, key in zip(views, ("pre_arrival", "in_stay", "guardrail")):
        with view:
            _flow(report, key)
    with views[3]:
        _overall(report)
