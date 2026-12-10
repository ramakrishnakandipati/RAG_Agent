"""mcp-pos-spa: spa, dining and cabana inventory with a 10% walk-in holdback."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastmcp import FastMCP  # noqa: E402

from mcp_servers import store  # noqa: E402

mcp = FastMCP("mcp-pos-spa")


@mcp.tool
def get_spa_availability(reservation_id: str = "-") -> dict:
    """Couples-spa slots sellable after the buffer."""
    return store.availability("spa_couples", reservation_id)


@mcp.tool
def get_dining_availability(reservation_id: str = "-") -> dict:
    """Chef's-table seats sellable after the buffer."""
    return store.availability("chef_table", reservation_id)


@mcp.tool
def get_cabana_availability(reservation_id: str = "-") -> dict:
    """Pool cabanas sellable after the buffer."""
    return store.availability("pool_cabana", reservation_id)


@mcp.tool
def book_ancillary_slot(reservation_id: str, resource: str) -> dict:
    """Book one spa_couples, chef_table, pool_cabana or late_checkout unit."""
    store.get(reservation_id)
    return store.book(reservation_id, resource)


if __name__ == "__main__":
    mcp.run(show_banner=False)
