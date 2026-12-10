"""Revenue analytics, and export of plots (PNG) and visualizations (HTML) to outputs/.

    python scripts/export_outputs.py
"""
from __future__ import annotations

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
        paths = (export_dashboard() + export_pricing(simulation)
                 + export_graph_diagram(engine.graph.get_graph().draw_mermaid()))
    finally:
        engine.close()
    print("\n".join(paths))


if __name__ == "__main__":
    main()
