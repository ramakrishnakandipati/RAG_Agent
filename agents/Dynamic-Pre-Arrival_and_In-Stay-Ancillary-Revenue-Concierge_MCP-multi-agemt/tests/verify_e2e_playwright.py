"""End-to-end check of Flask and Streamlit with screenshots. Starts both servers if they are not running.

    python tests/verify_e2e_playwright.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agents import config  # noqa: E402

API = f"http://127.0.0.1:{config.API_PORT}"
UI_PORT = int(os.getenv("ARC_UI_PORT", "8501"))
UI = f"http://127.0.0.1:{UI_PORT}"
log = config.get_logger("e2e")


def up(url: str) -> bool:
    try:
        return requests.get(url, timeout=3).status_code == 200
    except requests.RequestException:
        return False


def start(url: str, args: list[str], name: str, started: list) -> None:
    if up(url):
        return
    out = (config.LOG_DIR / f"{name}.out").open("w", encoding="utf-8")
    started.append(subprocess.Popen([sys.executable, *args], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT))
    for _ in range(180):
        if up(url):
            return
        time.sleep(1)
    raise RuntimeError(f"{name} did not start; see {config.LOG_DIR / (name + '.out')}")


def post(path: str, **body) -> dict:
    response = requests.post(f"{API}/api/v1/{path}", json=body, timeout=600)
    response.raise_for_status()
    return response.json()


def check_api() -> None:
    post("demo/reset")
    one = post("trigger/evaluate", reservation_id="RES-1001")
    assert one["status"] == "SENT" and one["offer"]["price"] == 140, one["status"]
    done = post("chat/reply", reservation_id="RES-1001", message="Can we do $115?")
    assert done["status"] == "ACCEPTED" and done["reply"]["charged"] == 115, done["reply"]
    two = post("trigger/evaluate", reservation_id="RES-1002")
    assert two["status"] == "DEFERRED", two["status"]
    assert post("demo/advance-clock", reservation_id="RES-1002")["status"] == "SENT"
    assert post("chat/reply", reservation_id="RES-1002", message="YES")["status"] == "ACCEPTED"
    post("trigger/evaluate", reservation_id="RES-1003", local_time="11:00")   # fatigue-cap example
    log.info("API flows passed")


def settle(page: Page, pause_ms: int = 2500) -> None:
    page.wait_for_timeout(700)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=600_000)
    page.wait_for_timeout(pause_ms)
    assert page.locator('[data-testid="stException"]').count() == 0, "Streamlit raised an exception"


def shot(page: Page, name: str) -> None:
    """Streamlit scrolls inside its own container, so grow the viewport to the content height."""
    height = page.evaluate("() => Math.max(document.querySelector('[data-testid=\"stMain\"]')?.scrollHeight || 0,"
                           " document.body.scrollHeight)")
    page.set_viewport_size({"width": 1440, "height": min(max(int(height), 900), 6000)})
    page.wait_for_timeout(1500)
    page.screenshot(path=config.SCREENSHOT_DIR / f"{name}.png")
    page.set_viewport_size({"width": 1440, "height": 900})
    log.info("screenshot %s", name)


def open_tab(page: Page, label: str) -> None:
    page.get_by_role("tab", name=label).click()
    settle(page)


def capture(page: Page) -> None:
    page.goto(f"{API}/apidocs/")
    page.get_by_text("/api/v1/chat/reply").first.wait_for()
    page.screenshot(path=config.SCREENSHOT_DIR / "01_flask_swagger.png", full_page=True)

    post("demo/reset")
    chat = page.locator('[data-testid="stChatMessage"]')
    page.goto(UI)
    page.get_by_role("tab", name=re.compile("Concierge Chat")).wait_for(timeout=120_000)
    settle(page)
    page.get_by_role("button", name=re.compile("Flow 1")).click()
    chat.get_by_text("has been added to your folio").wait_for(timeout=600_000)
    settle(page)
    shot(page, "02_tab1_chat_flow1")
    page.get_by_role("button", name=re.compile("Flow 2")).click()
    page.get_by_text("Held for quiet hours, delivered at").wait_for(timeout=600_000)
    chat.get_by_text("has been added to your folio").wait_for(timeout=600_000)
    settle(page)
    shot(page, "03_tab1_chat_flow2")

    post("demo/reset", reservation_id="RES-1001")
    open_tab(page, "🎛️ Simulator")
    page.get_by_role("button", name="Run agents").click()
    page.get_by_text("Outcome:").wait_for(timeout=600_000)
    settle(page)
    shot(page, "04_tab2_simulator")
    post("demo/reset", reservation_id="RES-1001")
    post("trigger/evaluate", reservation_id="RES-1001", weather="heavy_rain", local_time="14:00")
    post("chat/reply", reservation_id="RES-1001", message="Can we do $115?")
    for label, name in (("🛡️ Guardrails", "05_tab3_guardrails"), ("📈 Pricing Lab", "06_tab5_pricing_lab"),
                        ("🔍 Execution Trace", "07_tab4_trace"), ("📂 Outputs Gallery", "08_tab6_gallery")):
        open_tab(page, label)
        shot(page, name)

    open_tab(page, "🔁 End-to-End Flows")
    page.get_by_role("button", name=re.compile("Run all end-to-end flows")).click()
    page.get_by_text("Last run").wait_for(timeout=900_000)
    settle(page, 4000)
    for label, name in (("Pre-arrival flow", "09_tab7_flow_pre_arrival"), ("In-stay flow", "10_tab7_flow_in_stay"),
                        ("Guardrail flow", "11_tab7_flow_guardrail"), ("Overall metrics", "12_tab7_flow_overall")):
        open_tab(page, "🔁 End-to-End Flows")
        open_tab(page, label)
        if heading := {"Pre-arrival flow": "Flow A", "In-stay flow": "Flow B", "Guardrail flow": "Flow C"}.get(label):
            page.get_by_role("heading", name=re.compile(heading)).wait_for(timeout=30_000)   # right flow shown
        shot(page, name)


def render_diagrams(page: Page) -> None:
    """Export the README's Mermaid diagrams as static SVG and PNG. Needs the Mermaid CDN once."""
    blocks = re.findall(r"```mermaid\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S)
    try:
        page.set_content("<body style='background:#fff;margin:0'><div id='out' style='width:1300px'></div></body>")
        page.add_script_tag(url="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js")
        page.evaluate("() => mermaid.initialize({startOnLoad: false})")
    except Exception as exc:
        log.warning("diagrams skipped, Mermaid CDN unavailable: %s", exc)
        return
    for name, source in zip(["architecture", "flow1_sequence", "flow2_sequence",
             "flow_a_metrics", "flow_b_metrics", "flow_c_metrics"], blocks):
        svg = page.evaluate("async ([id, src]) => { const r = await mermaid.render(id, src);"
                            " document.getElementById('out').innerHTML = r.svg; return r.svg; }", [name, source])
        (config.VIZ_DIR / f"{name}.html").write_text(
            f"<!DOCTYPE html><meta charset='utf-8'><body style='background:#fff'>{svg}", encoding="utf-8")
        page.locator("#out svg").screenshot(path=config.VIZ_DIR / f"{name}.png")


def main() -> None:
    started: list[subprocess.Popen] = []
    try:
        start(f"{API}/api/v1/health", ["api/app.py"], "flask", started)
        start(f"{UI}/_stcore/health", ["-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless=true",
                                       f"--server.port={UI_PORT}", "--server.address=127.0.0.1",
                                       "--browser.gatherUsageStats=false"], "streamlit", started)
        check_api()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.set_default_timeout(120_000)
            render_diagrams(page)
            capture(page)
            browser.close()
        log.info("E2E verification passed; screenshots in %s", config.SCREENSHOT_DIR)
    finally:
        for process in started:
            process.terminate()


if __name__ == "__main__":
    main()
