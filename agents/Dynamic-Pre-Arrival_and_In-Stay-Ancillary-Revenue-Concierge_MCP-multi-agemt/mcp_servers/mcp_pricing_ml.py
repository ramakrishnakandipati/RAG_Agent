"""mcp-pricing-ml: XGBoost propensity inference and margin-floor bundle pricing."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastmcp import FastMCP  # noqa: E402

from data import synthetic_generator as gen  # noqa: E402
from mcp_servers import store  # noqa: E402
from ml import train_propensity_pricing as ml  # noqa: E402

mcp = FastMCP("mcp-pricing-ml")


@mcp.tool
def score_propensity(reservation_id: str, discount_pct: float = 0.20) -> dict:
    """Conversion probability for each trained offer."""
    guest = store.get(reservation_id)
    return {t: round(float(ml.propensity(guest, t, [discount_pct])[0]), 4) for t in gen.TARGETS}


@mcp.tool
def optimize_bundle_price(reservation_id: str, components: list[str]) -> dict:
    """Best 0-25% discount for a bundle, never below the gross-margin floor."""
    return ml.optimize_price(store.get(reservation_id), components)


if __name__ == "__main__":
    mcp.run(show_banner=False)
