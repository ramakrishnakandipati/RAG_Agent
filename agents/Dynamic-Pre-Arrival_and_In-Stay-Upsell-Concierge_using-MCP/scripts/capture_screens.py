"""Screenshot Swagger UI and the five Streamlit tabs into outputs/screens/.

Needs the API and UI running, plus: playwright install chromium

    python scripts/capture_screens.py              # read-only screenshots
    python scripts/capture_screens.py --run-flow   # also trigger an offer in tab 1 (writes to the database)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from playwright.sync_api import Page, sync_playwright  # noqa: E402

import config  # noqa: E402

TABS = [("1 · Concierge Simulator", "tab1_simulator"), ("2 · In-Stay Triggers", "tab2_in_stay"),
        ("3 · Trace Inspector", "tab3_traces"), ("4 · Pricing Lab", "tab4_pricing_lab"),
        ("5 · Revenue Dashboard", "tab5_revenue")]


def settle(page: Page, pause_ms: int = 2500) -> None:
    """Wait for Streamlit to finish rerunning, then for charts to draw."""
    page.wait_for_timeout(500)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=120_000)
    page.wait_for_timeout(pause_ms)


def shot(page: Page, name: str) -> None:
    """Streamlit scrolls inside its own container, so grow the viewport to the content height."""
    height = page.evaluate(
        "() => { const m = document.querySelector('[data-testid=\"stMain\"]'); "
        "return Math.max(m ? m.scrollHeight : 0, document.body.scrollHeight); }")
    page.set_viewport_size({"width": 1440, "height": min(max(int(height), 900), 3200)})
    page.wait_for_timeout(1200)
    path = config.SCREENS_DIR / f"{name}.png"
    page.screenshot(path=path)
    print(path)
    page.set_viewport_size({"width": 1440, "height": 900})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-flow", action="store_true", help="trigger a pre-arrival offer before capturing tab 1")
    args = parser.parse_args()
    config.ensure_dirs()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(f"{config.API_URL}/apidocs/", wait_until="networkidle")
        page.screenshot(path=config.SCREENS_DIR / "swagger_apidocs.png", full_page=True)
        print(config.SCREENS_DIR / "swagger_apidocs.png")

        page.goto(config.UI_URL)
        page.get_by_role("tab", name=TABS[0][0]).wait_for(timeout=360_000)
        settle(page)
        if args.run_flow:
            page.get_by_role("button", name="Trigger T-48h Pre-Arrival Concierge").click()
            page.get_by_text("Flow finished").wait_for(timeout=360_000)
            settle(page)
        for label, name in TABS:
            page.get_by_role("tab", name=label).click()
            settle(page)
            shot(page, name)
        browser.close()


if __name__ == "__main__":
    main()
