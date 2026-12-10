#!/usr/bin/env bash
# data -> cards -> training -> Flask -> Streamlit -> Playwright screenshots
#   ./run_all.sh            run the pipeline, then keep both servers up (Ctrl-C to stop)
#   ./run_all.sh --exit     run the pipeline and stop the servers
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export PYTHONUTF8=1
"$PY" data/synthetic_generator.py
"$PY" assets/generate_property_cards.py
"$PY" ml/train_propensity_pricing.py

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
"$PY" api/app.py > outputs/logs/flask.out 2>&1 & PIDS+=($!)
"$PY" -m streamlit run ui/streamlit_app.py --server.headless=true --server.port="${ARC_UI_PORT:-8501}" \
  --server.address=127.0.0.1 --browser.gatherUsageStats=false > outputs/logs/streamlit.out 2>&1 & PIDS+=($!)
"$PY" - <<'PYWAIT'
import os, time, urllib.request
for url in (f"http://127.0.0.1:{os.getenv('ARC_API_PORT','5000')}/api/v1/health",
            f"http://127.0.0.1:{os.getenv('ARC_UI_PORT','8501')}/_stcore/health"):
    for _ in range(180):
        try:
            urllib.request.urlopen(url, timeout=3); break
        except OSError:
            time.sleep(1)
    else:
        raise SystemExit(f"not reachable: {url}")
PYWAIT
"$PY" tests/verify_e2e_playwright.py
if [[ "${1:-}" != "--exit" ]]; then
  echo "API http://127.0.0.1:${ARC_API_PORT:-5000}/apidocs  UI http://127.0.0.1:${ARC_UI_PORT:-8501}"
  wait
fi
