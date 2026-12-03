"""Capture two dialogs from the Streamlit Agent Chat tab.

Output: presentation/assets/chat_<flow>_<turn>.png (used by build_deck.js and the README) and assets/chat_transcripts.json.
The runs append to outputs/logs like any chat run. Re-run prepare_assets.py afterwards to refresh assets/sizes.json."""
import json, os, subprocess, sys, time
from pathlib import Path
import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "assets"
PORT = 8513
FLOWS = {  # flow -> [(message, needs confirmation)]
    "parity": [("Run the parity breach flow", True), ("What happened to it?", False)],
    "followup": [("Run the happy path flow", True), ("run it again on-property", True)],
}


def idle(pg):
    pg.wait_for_timeout(1200)
    pg.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=240000)
    pg.wait_for_timeout(1500)


def shot(pg, path):
    """Crop to the chat log plus its buttons (the long 'Latest run details' section is left out)."""
    panel = pg.get_by_role("tabpanel").filter(visible=True)
    box = panel.bounding_box()
    msgs = panel.locator('[data-testid="stChatMessage"]')
    top = msgs.first.bounding_box()["y"] - 12
    end = panel.locator('[data-testid="stChatInput"]').bounding_box()
    clear = panel.get_by_role("button", name="Clear chat").bounding_box()
    bottom = max(end["y"] + end["height"], clear["y"] + clear["height"]) + 12
    pg.screenshot(path=str(path), clip={"x": box["x"] - 8, "y": top, "width": box["width"] + 16, "height": bottom - top})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui_streamlit/dashboard.py", "--server.port", str(PORT), "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    transcripts = {}
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                if requests.get(f"http://127.0.0.1:{PORT}/_stcore/health", timeout=2).status_code == 200: break
            except Exception:
                time.sleep(1)
        with sync_playwright() as p:
            br = p.chromium.launch()
            for name, turns in FLOWS.items():
                pg = br.new_context(viewport={"width": 1100, "height": 3600}, device_scale_factor=2).new_page()  # new session per flow
                pg.goto(f"http://127.0.0.1:{PORT}"); pg.wait_for_selector("text=Operations Dashboard", timeout=90000); idle(pg)
                pg.get_by_role("tab", name="Agent Chat").click(); pg.wait_for_timeout(800)
                for n, (message, confirm) in enumerate(turns, 1):
                    box = pg.locator('[data-testid="stChatInput"] textarea')
                    box.fill(message); box.press("Enter"); idle(pg)
                    if confirm:
                        pg.get_by_role("button", name="Confirm run").click(); idle(pg)
                    shot(pg, OUT / f"chat_{name}_{n}.png")
                    transcripts[name] = pg.locator('[data-testid="stChatMessage"]').all_inner_texts()
                    print("captured", name, n)
                pg.context.close()
            br.close()
    finally:
        proc.terminate()
    (OUT / "chat_transcripts.json").write_text(json.dumps(transcripts, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
