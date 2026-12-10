"""Revenue analytics, and export of plots (PNG) and visualizations (HTML) to outputs/.

    python scripts/export_outputs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402


def analytics_summary(source: str = "all") -> dict[str, Any]:
    """KPIs from offer_history joined to the folio. source: all, live or seed."""
    if source not in ("all", "live", "seed"):
        raise ValueError("source must be all, live or seed")
    where, params = ("", ()) if source == "all" else ("WHERE o.source=?", (source,))
    join = "FROM offer_history o LEFT JOIN folio_ledger f ON f.offer_id=o.offer_id " + where
    metrics = ("COUNT(*) AS offers, SUM(o.status<>'BLOCKED') AS dispatched, SUM(o.status='ACCEPTED') AS accepted, "
               "COALESCE(SUM(f.amount),0) AS revenue, COALESCE(SUM(f.amount-f.marginal_cost),0) AS net_margin")

    def grouped(column: str) -> list[dict[str, Any]]:
        rows = config.query(f"SELECT {column} AS key, {metrics} {join} GROUP BY {column} ORDER BY {column}", params)
        for row in rows:
            row["acceptance_rate"] = round(row["accepted"] / row["dispatched"], 4) if row["dispatched"] else 0.0
        return rows

    total = config.query_one(f"SELECT {metrics} {join}", params)
    revenue, dispatched, accepted = total["revenue"], total["dispatched"] or 0, total["accepted"] or 0
    room_nights = config.query_one("SELECT COALESCE(SUM(nights),0) AS n FROM reservations")["n"]
    room_revenue = config.query_one(
        f"SELECT COALESCE(SUM(f.amount),0) AS v {join} {'AND' if where else 'WHERE'} o.category='room'", params)["v"]
    folio_where = "" if source == "all" else "WHERE o.source=?"
    return {
        "source": source,
        "contains_synthetic_data": source != "live",
        "incremental_ancillary_revenue": round(revenue, 2),
        "offers_dispatched": dispatched,
        "offers_accepted": accepted,
        "offers_blocked": (total["offers"] or 0) - dispatched,
        "conversion_rate": round(accepted / dispatched, 4) if dispatched else 0.0,
        "net_margin_pct": round(total["net_margin"] / revenue, 4) if revenue else 0.0,
        "adr_lift": round(room_revenue / room_nights, 2) if room_nights else 0.0,
        "category_mix": grouped("o.category"),
        "weather_breakdown": grouped("o.weather_condition"),
        "folio_log": config.query(
            "SELECT f.entry_id, f.reservation_id, f.description, f.category, f.amount, f.posted_at, "
            f"COALESCE(o.source,'live') AS source FROM folio_ledger f LEFT JOIN offer_history o "
            f"ON o.offer_id=f.offer_id {folio_where} ORDER BY f.posted_at DESC, f.entry_id DESC LIMIT 50", params),
    }


def dashboard_figures(summary: dict[str, Any]) -> dict[str, Any]:
    import plotly.express as px
    import plotly.graph_objects as go

    mix, weather = summary["category_mix"], summary["weather_breakdown"]
    kpis = go.Figure()
    for index, (title, value, fmt, prefix) in enumerate([
            ("Incremental revenue", summary["incremental_ancillary_revenue"], ",.0f", "$"),
            ("Conversion rate", summary["conversion_rate"], ".1%", ""),
            ("Net margin", summary["net_margin_pct"], ".1%", ""),
            ("ADR lift per room night", summary["adr_lift"], ",.2f", "$")]):
        kpis.add_trace(go.Indicator(mode="number", value=value, title={"text": title},
                                    number={"valueformat": fmt, "prefix": prefix},
                                    domain={"row": 0, "column": index}))
    kpis.update_layout(grid={"rows": 1, "columns": 4}, height=240,
                       title=f"Upsell KPIs ({summary['source']} data)")
    return {
        "kpi_cards": kpis,
        "category_mix": px.pie(names=[r["key"] for r in mix], values=[r["revenue"] for r in mix], hole=0.45,
                               title="Revenue by category"),
        "acceptance_by_category": px.bar(x=[r["key"] for r in mix], y=[r["acceptance_rate"] for r in mix],
                                         title="Acceptance rate by category",
                                         labels={"x": "Category", "y": "Acceptance rate"}),
        "weather_pivot": px.bar(x=[r["key"] or "n/a" for r in weather], y=[r["revenue"] for r in weather],
                                title="Revenue by weather pivot", labels={"x": "Condition", "y": "Revenue ($)"}),
    }


def pricing_figure(simulation: dict[str, Any]):
    """Propensity and expected margin against price, with the optimum and the hard margin floor."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    curve, optimal, floor = simulation["curve"], simulation["optimal"], simulation["margin_floor"]
    prices = [p["price"] for p in curve]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=prices, y=[p["propensity"] for p in curve], name="Conversion propensity"))
    fig.add_trace(go.Scatter(x=prices, y=[p["expected_margin"] for p in curve], name="Expected net margin ($)"),
                  secondary_y=True)
    if optimal["feasible"]:
        fig.add_vline(x=optimal["final_price"], line_dash="dash", line_color="green",
                      annotation_text=f"optimal ${optimal['final_price']:.0f}")
    fig.add_vline(x=floor, line_color="red", annotation_text=f"margin floor ${floor:.0f}")
    fig.add_vrect(x0=min(floor, min(prices)) * 0.95, x1=floor, fillcolor="red", opacity=0.08, line_width=0)
    fig.update_layout(title="Price, propensity and margin", xaxis_title="Offer price ($)",
                      hovermode="x unified", legend={"orientation": "h", "y": -0.2})
    fig.update_yaxes(title_text="Propensity", secondary_y=False)
    fig.update_yaxes(title_text="Expected margin ($)", secondary_y=True)
    return fig


STAGES = ["gather_mcp_context", "contextual_pivot_and_ml_pricing", "qwen_vl_visual_pitch",
          "deterministic_guardrail_audit", "dispatch_and_checkpoint", "parse_reply_and_fulfill"]
STAGE_LABELS = dict(zip(STAGES, ["1 MCP context", "2 Pivot + ML pricing", "3 Qwen3-VL pitch", "4 Guardrail audit",
                                 "5 Dispatch + pause", "6 Reply + fulfil"]))


def flow_metrics() -> dict[str, Any]:
    """Per-stage and overall metrics of every live execution, from execution_traces."""
    traces = config.query("SELECT offer_id, node, status, latency_ms, output_json FROM execution_traces ORDER BY id")
    offers = {r["offer_id"]: r for r in config.query(
        "SELECT o.offer_id, o.status, o.final_price, o.marginal_cost, f.amount FROM offer_history o "
        "LEFT JOIN folio_ledger f ON f.offer_id=o.offer_id WHERE o.source='live'")}
    runs: dict[str, list[dict[str, Any]]] = {}
    for row in traces:
        runs.setdefault(row["offer_id"], []).append(row)

    stages = []
    for node in STAGES:
        rows = [t for t in traces if t["node"] == node]
        times = sorted(t["latency_ms"] for t in rows)
        stages.append({
            "stage": STAGE_LABELS[node], "node": node, "executions": len(rows),
            "errors": sum(t["status"] == "ERROR" for t in rows),
            "avg_ms": round(sum(times) / len(times), 1) if times else 0.0,
            "p95_ms": round(times[max(0, -(-95 * len(times) // 100) - 1)], 1) if times else 0.0,
        })

    outcomes: dict[str, int] = {}
    for offer_id, rows in runs.items():
        if offer_id in offers:
            status = offers[offer_id]["status"]
        elif any(t["status"] == "ERROR" for t in rows):
            status = "ERROR"
        elif any(t["node"] == "deterministic_guardrail_audit" for t in rows):
            status = "BLOCKED"
        else:
            status = "NO_OFFER"
        outcomes[status] = outcomes.get(status, 0) + 1

    audits = [json.loads(t["output_json"]) for t in traces
              if t["node"] == "deterministic_guardrail_audit" and t["status"] == "OK"]
    vlm = [v for v in (json.loads(t["output_json"]).get("vlm") for t in traces
                       if t["node"] == "qwen_vl_visual_pitch" and t["status"] == "OK") if v and v["mode"] == "live"]
    dispatched = sum(n for s, n in outcomes.items() if s in ("SENT", "ACCEPTED", "DECLINED", "EXPIRED"))
    revenue = sum(o["amount"] or 0 for o in offers.values())
    margin = sum(o["amount"] - o["marginal_cost"] for o in offers.values() if o["amount"])
    return {
        "stages": stages, "outcomes": outcomes,
        "overall": {
            "runs": len(runs), "dispatched": dispatched, "accepted": outcomes.get("ACCEPTED", 0),
            "conversion_rate": round(outcomes.get("ACCEPTED", 0) / dispatched, 4) if dispatched else 0.0,
            "guardrail_pass_rate": round(sum(a["passed"] for a in audits) / len(audits), 4) if audits else 0.0,
            "revenue": round(revenue, 2), "net_margin_pct": round(margin / revenue, 4) if revenue else 0.0,
            "avg_processing_ms": round(sum(t["latency_ms"] for t in traces) / len(runs), 1) if runs else 0.0,
            "avg_vlm_ms": round(sum(v["latency_ms"] for v in vlm) / len(vlm), 1) if vlm else 0.0,
            "vlm_tokens": sum(v.get("prompt_tokens", 0) + v.get("completion_tokens", 0) for v in vlm),
        },
    }


def flow_figures(metrics: dict[str, Any]) -> dict[str, Any]:
    import plotly.express as px

    stages, outcomes = metrics["stages"], metrics["outcomes"]
    return {
        "stage_latency": px.bar(
            x=[s["avg_ms"] for s in stages], y=[s["stage"] for s in stages], orientation="h", log_x=True,
            title="Average latency per stage (log scale)", labels={"x": "ms", "y": ""},
        ).update_yaxes(autorange="reversed"),
        "run_outcomes": px.bar(x=list(outcomes), y=list(outcomes.values()), title="Run outcomes",
                               labels={"x": "Outcome", "y": "Runs"}),
    }


def export_flows() -> list[str]:
    """Write flow charts (HTML) and a stage latency PNG."""
    from matplotlib.figure import Figure

    config.ensure_dirs()
    metrics = flow_metrics()
    paths = []
    for name, figure in flow_figures(metrics).items():
        path = config.VIZ_DIR / f"{name}.html"
        figure.write_html(path, include_plotlyjs="cdn")
        paths.append(str(path))
    figure = Figure(figsize=(8, 4.5))
    axis = figure.subplots()
    labels = [s["stage"] for s in metrics["stages"]][::-1]
    axis.barh(labels, [s["avg_ms"] for s in metrics["stages"]][::-1])
    axis.set(xscale="symlog", xlabel="average ms (log scale)", title="Latency per stage")
    figure.tight_layout()
    path = config.PLOTS_DIR / "stage_latency.png"
    figure.savefig(path, dpi=130)
    return [*paths, str(path)]


def export_dashboard(source: str = "all") -> list[str]:
    config.ensure_dirs()
    paths = []
    for name, figure in dashboard_figures(analytics_summary(source)).items():
        path = config.VIZ_DIR / f"{name}.html"
        figure.write_html(path, include_plotlyjs="cdn")
        paths.append(str(path))
    return paths


def export_pricing(simulation: dict[str, Any], label: str = "pricing_simulation") -> list[str]:
    """Write the interactive curve and a static margin-floor PNG."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    config.ensure_dirs()
    html = config.VIZ_DIR / f"{label}.html"
    pricing_figure(simulation).write_html(html, include_plotlyjs="cdn")
    curve, floor = simulation["curve"], simulation["margin_floor"]
    prices = [p["price"] for p in curve]
    paths = [str(html)]
    for key, title, name in (("propensity", "Propensity vs price", "propensity_curve"),
                             ("expected_margin", "Expected margin and margin floor", "margin_floor")):
        figure = Figure(figsize=(7, 4.5))
        axis = figure.subplots()
        axis.plot(prices, [p[key] for p in curve])
        axis.axvline(floor, color="red", label=f"floor ${floor:.0f}")
        if simulation["optimal"]["feasible"]:
            axis.axvline(simulation["optimal"]["final_price"], color="green", linestyle="--", label="optimal")
        axis.set(xlabel="Offer price ($)", ylabel=key.replace("_", " "), title=title)
        axis.legend()
        figure.tight_layout()
        path = config.PLOTS_DIR / f"{name}.png"
        figure.savefig(path, dpi=130)
        paths.append(str(path))
    return paths


def export_graph_diagram(mermaid: str) -> list[str]:
    config.ensure_dirs()
    source = config.VIZ_DIR / "langgraph.mmd"
    source.write_text(mermaid, encoding="utf-8")
    page = config.VIZ_DIR / "langgraph.html"
    page.write_text(
        "<!doctype html><meta charset='utf-8'><title>LangGraph state machine</title>"
        f"<pre class='mermaid'>{mermaid}</pre><script type='module'>"
        "import m from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';"
        "m.initialize({startOnLoad:true});</script>", encoding="utf-8")
    return [str(source), str(page)]


def main() -> None:
    from agent.graph import ConciergeEngine
    from data.seed_generator import init_database

    init_database()
    engine = ConciergeEngine()
    try:
        simulation = engine.bridge.call("ml_pricing", "simulate_pricing")["result"]
        paths = (export_dashboard() + export_flows() + export_pricing(simulation)
                 + export_graph_diagram(engine.graph.get_graph().draw_mermaid()))
    finally:
        engine.close()
    print("\n".join(paths))


if __name__ == "__main__":
    main()
