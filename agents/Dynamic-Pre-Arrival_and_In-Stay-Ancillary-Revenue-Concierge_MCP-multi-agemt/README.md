# Dynamic Pre-Arrival & In-Stay Ancillary Revenue Concierge

A local demo that scores guest propensity, builds a priced bundle, passes it through guest-protection
guardrails, negotiates over simulated SMS/WhatsApp and posts the charge to a mock folio.

**Stack:** Qwen3-VL-30B-A3B-Instruct, LangGraph, FastMCP, XGBoost (CUDA), Flask + Flasgger, Streamlit.

> Scope: data is synthetic, no message is really sent, the property systems are mocks, state is held in
> memory, and the API has no authentication. Do not expose it to a network.

## Who decides what

| Decision | Made by |
|---|---|
| Price, discount, margin floor | XGBoost scores + rules in `config/property_rules.yaml` |
| Perk deduplication, inventory buffer, quiet hours, fatigue cap | Code |
| Consent to charge | Code, from the guest's own words. The model can only make the outcome more cautious |
| Pitch copy, image reading, reply classification, chart QA | Qwen3-VL (output validated, template fallback) |

## 1. System and MCP architecture

```mermaid
flowchart TD
    T["Trigger<br/>(T-48h, check-in, weather shift)"] --> A1
    subgraph LG["LangGraph (MemorySaver checkpoints)"]
        A1["context_node<br/>context + propensity"] --> A2["merchandising_node<br/>dedup, holdback, price, visual pitch"]
        A2 --> GW{"gateway_node<br/>fatigue and quiet hours"}
        GW -- "sent" --> W(["interrupt: await guest reply"])
        GW -- "quiet hours" --> D["held until 08:05"] --> W
        GW -- "fatigue cap" --> X["suppressed and audited"]
        W --> A3["negotiation_node<br/>intent, margin check, fulfil"]
        A3 -- "still negotiating" --> W
    end
    PG["MCP Policy Gateway<br/>(all tool calls)"]
    A1 & A2 & A3 --> PG
    PG --> PMS[("mcp-pms")]
    PG --> POS[("mcp-pos-spa")]
    PG --> ML[("mcp-pricing-ml")]
    VLM[["Qwen3-VL-30B-A3B-Instruct<br/>OpenAI-compatible server"]]
    A1 & A2 & A3 <--> VLM
```

## 2. Flow 1: rainy pivot, counter-offer, folio posting

```mermaid
sequenceDiagram
    participant G as Guest (Silver, BAR)
    participant A as Flask + LangGraph
    participant M as MCP servers
    participant V as Qwen3-VL
    A->>M: reservation (forecast sunny to heavy rain)
    A->>M: perks, sellable spa and suite, optimise price
    M-->>A: $140 (20% off $175), floor $95
    A->>V: property cards + offer facts
    V-->>A: visual observations + SMS copy
    A->>G: Couples Spa + Ocean Suite for $140
    G->>A: Can we do $115?
    A->>V: classify reply
    Note over A: amount read by code, 115 >= 95
    A->>M: book spa, upgrade room, post $115 once
    A->>G: Booked, $115 on your folio
```

## 3. Flow 2: Platinum deduplication, quiet hours, buffered booking

```mermaid
sequenceDiagram
    participant G as Guest (Platinum, BB_INCL)
    participant A as Flask + LangGraph
    participant M as MCP servers
    A->>M: reservation at 22:15
    A->>M: check perks
    M-->>A: strip breakfast and late checkout
    A->>M: dining availability (10% held back)
    A->>A: price dinner, draft message
    Note over A: QUIET_HOURS_DEFERRED to 08:05
    A->>G: (08:05) Chef's Tasting Dinner
    G->>A: YES
    A->>M: book table within buffer, post folio charge
    A->>G: Booked
```

## Setup

### Model server
**LM Studio (default, tested on Windows with an RTX 3090):** load `qwen3-vl-30b-a3b-instruct`
(Q4_K_M GGUF with its `mmproj` file) and start the server on port 1234.

**vLLM (Linux/WSL2, not tested here; unquantised weights need well over 24 GB):**
```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct --port 8000 --limit-mm-per-prompt '{"image":4}'
export OPENAI_BASE_URL=http://localhost:8000/v1 MODEL_NAME=Qwen/Qwen3-VL-30B-A3B-Instruct
```

If no server is reachable everything still runs with rules and templates, and the UI says so.
`LLM_MODE=fallback` forces that.

### Python
Windows long paths are often disabled and this folder name is long, so create the venv on a short path.
```powershell
python -m venv D:\venvs\arc
D:\venvs\arc\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```

### Run
```bash
./run_all.sh            # Git Bash or Linux. Add --exit to stop the servers afterwards
.\run_all.ps1           # PowerShell, same steps and flag
```
Or by hand:
```bash
python data/synthetic_generator.py
python assets/generate_property_cards.py
python ml/train_propensity_pricing.py
python api/app.py                      # http://127.0.0.1:5000/apidocs
streamlit run ui/streamlit_app.py      # http://127.0.0.1:8501 (second terminal)
pytest tests/test_guardrails.py        # no model or servers needed
```

Environment: `OPENAI_BASE_URL`, `MODEL_NAME`, `LLM_MODE` (auto, live, fallback), `LLM_TIMEOUT_S`,
`ARC_API_PORT`, `ARC_UI_PORT`.

## API examples
```bash
B=http://127.0.0.1:5000/api/v1
curl $B/health
curl $B/reservations
curl -X POST $B/trigger/evaluate -H "Content-Type: application/json" -d '{"reservation_id":"RES-1001"}'
curl -X POST $B/chat/reply -H "Content-Type: application/json" -d '{"reservation_id":"RES-1001","message":"Can we do $115?"}'
curl "$B/guardrails/audit?limit=20"
curl $B/outputs/summary
curl -X POST $B/demo/advance-clock -H "Content-Type: application/json" -d '{"reservation_id":"RES-1002"}'
curl -X POST $B/demo/reset -H "Content-Type: application/json" -d '{}'
```

## Guardrails
- **Perk deduplication:** `perks` in the YAML, logged as `PERK_DEDUPLICATED`.
- **10% holdback:** `max(0, available - ceil(total * 0.10))`, logged as `BUFFER_HOLDBACK`.
- **Fatigue cap:** no proactive message once 2 have been sent. **Quiet hours:** 21:00-08:00, released 08:05.
  Replies to a guest's own message are not limited.
- **Counter-offers:** below the floor gets a counter that never goes under it. Set
  `require_explicit_confirmation: true` to require a YES before any counter-offer is charged.

## About the numbers
The $140 price in Flow 1 is a tuned scenario: the synthetic data assumes guests respond sharply at a
20% discount, and list prices were chosen to match the brief. Model metrics describe synthetic data
only and say nothing about real guests. The VLM chart audit is a model's opinion, not a verified review.

## outputs/
| Folder | Contents |
|---|---|
| `plots/` | ROC curves, feature importance, margin surface, weather uplift |
| `visualizations/` | Revenue Sankey, guardrail breakdown, rendered Mermaid diagrams |
| `screenshots/` | Swagger UI and all six Streamlit tabs |
| `logs/` | `pipeline_execution.log`, `ml_training_metrics.json`, `guardrail_audit.csv`, `vlm_chart_audit.json`, `e2e_chat_transcripts.json` |
