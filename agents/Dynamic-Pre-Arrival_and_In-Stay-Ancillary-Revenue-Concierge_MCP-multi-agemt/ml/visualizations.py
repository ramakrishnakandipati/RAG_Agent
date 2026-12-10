"""Interactive Plotly exports built from folio charges and the guardrail audit trail."""
from __future__ import annotations

from collections import Counter

import plotly.graph_objects as go

from agents import config
from mcp_servers import store

BLUE = "#257de0"


def sankey_figure() -> go.Figure:
    """Revenue actually posted to folios: loyalty tier -> offer."""
    flows: Counter = Counter()
    for guest in store.reservations.values():
        for line in guest["folio"]:
            flows[(f"{guest['loyalty_tier']} guests", line["description"])] += line["amount"]
    if not flows:
        fig = go.Figure()
        fig.add_annotation(text="No folio revenue yet. Run a flow first.", showarrow=False)
        fig.update_layout(title="Ancillary revenue by loyalty tier and offer", template="plotly_white")
        return fig
    labels = sorted({a for a, _ in flows}) + sorted({b for _, b in flows})
    index = {name: i for i, name in enumerate(labels)}
    fig = go.Figure(go.Sankey(
        node={"label": labels, "color": BLUE, "pad": 24},
        link={"source": [index[a] for a, _ in flows], "target": [index[b] for _, b in flows],
              "value": list(flows.values()), "color": "rgba(37,125,224,0.3)"},
        valueformat="$,.0f"))
    fig.update_layout(title=f"Ancillary revenue by loyalty tier and offer (${sum(flows.values()):,.0f})")
    return fig


def guardrail_figure() -> go.Figure:
    counts = Counter(row["event"] for row in store.audit_rows(100000))
    names = sorted(counts, key=counts.get)
    fig = go.Figure(go.Bar(x=[counts[n] for n in names], y=names, orientation="h", marker_color=BLUE,
                           text=[counts[n] for n in names], textposition="outside", cliponaxis=False))
    fig.update_layout(title="Guardrail events recorded", xaxis_title="Events", template="plotly_white",
                      margin={"l": 220})
    return fig


def export() -> list[str]:
    """Best effort: a chart problem must never fail a request that already booked or charged."""
    try:
        return _write()
    except Exception:
        config.get_logger("viz").exception("visualization export failed")
        return []


def _write() -> list[str]:
    paths = []
    for name, figure in (("ancillary_revenue_sankey", sankey_figure()),
                         ("guardrail_blocks_breakdown", guardrail_figure())):
        path = config.VIZ_DIR / f"{name}.html"
        figure.write_html(path, include_plotlyjs="cdn")
        paths.append(str(path))
    return paths
