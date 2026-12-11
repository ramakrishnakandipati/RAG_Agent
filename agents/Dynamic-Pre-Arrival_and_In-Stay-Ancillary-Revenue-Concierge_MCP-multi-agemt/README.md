# Dynamic Pre-Arrival & In-Stay Ancillary Revenue Concierge

A local demo that scores guest propensity, builds a priced bundle, passes it through guest-protection
guardrails, negotiates over simulated SMS/WhatsApp and posts the charge to a mock folio.

The app has seven tabs; see [End-to-end flows and metrics](#end-to-end-flows-and-metrics).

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

## End-to-end flows and metrics

The **End-to-End Flows** tab runs six scripted examples, two per flow, through the real graph, MCP servers and guardrails. `POST /api/v1/flows/run` does the same and writes `outputs/logs/flow_metrics.json`. A run resets demo state first.

The figures below come from one run on 2026-12-10 18:02:55 with `qwen3-vl-30b-a3b-instruct` on an RTX 3090. Replies are scripted, so conversion and revenue describe the system's behaviour, not guest demand. Latency and token counts vary between runs.

### Flow A · Pre-arrival pivot and negotiation

Forecast turns wet, an indoor bundle is priced and pitched, the guest negotiates.

```mermaid
flowchart LR
    context_node["1. Context<br/>2 runs, avg 3,019 ms<br/>4 MCP, 2 model calls<br/>0 guardrail events"]
    merchandising_node["2. Price + pitch<br/>2 runs, avg 4,045 ms<br/>8 MCP, 2 model calls<br/>6 guardrail events"]
    gateway_node["3. Gateway<br/>2 runs, avg 0.0 ms<br/>0 MCP, 0 model calls<br/>0 guardrail events"]
    negotiation_node["5. Negotiate<br/>3 runs, avg 3,186 ms<br/>6 MCP, 3 model calls<br/>1 guardrail events"]
    context_node --> merchandising_node
    merchandising_node --> gateway_node
    gateway_node --> negotiation_node
    negotiation_node --> done(["Book + folio"])
```

#### A1. Counter-offer above the floor: Maya Chen (`RES-1001`)

> **Concierge** (14:00): Hi Maya, enjoy a couples spa ritual with side-by-side massage & heated hydrotherapy pool, plus an ocean suite upgrade with private plunge pool & sea view. All for $140. Reply YES to book.  
> **Guest** (14:00): Can we do $115?  
> **Concierge** (14:00): Done! Couples Spa Ritual + Ocean Suite Upgrade is booked and $115 has been added to your folio.  

| Stage | Result | Latency | MCP | Model | Tokens | Guardrail events |
|---|---|--:|--:|--:|--:|---|
| 1. Context & propensity | favours indoor; top propensity couples_spa_package 86% | 2,919 ms | 2 | 1 | 117 | - |
| 2. Merchandising & pitch | $140 (20% off $175), floor $95, P(accept) 70% | 4,198 ms | 4 | 1 | 1162 | BUFFER_HOLDBACK |
| 3. Policy gateway | ALLOWED | 0.0 ms | 0 | 0 | 0 | - |
| 5. Negotiation & fulfilment | COUNTER_OFFER -> ACCEPTED, charged $115 | 2,449 ms | 3 | 1 | 103 | - |

**Outcome ACCEPTED** · revenue $115 · margin $58 · discount $60 · 9.6 s total

#### A2. Low offer, counter, then yes: Priya Nair (`RES-1004`)

> **Concierge** (10:30): Hi Priya, enjoy a Couples Spa Ritual & Ocean Suite Upgrade for $140. Reply YES to book.  
> **Guest** (10:30): Would you take $85 for the spa + upgrade?  
> **Concierge** (10:30): I can't do $85, but I can offer $115. Reply YES to book it.  
> **Guest** (10:30): Yes please  
> **Concierge** (10:30): Done! Couples Spa Ritual + Ocean Suite Upgrade is booked and $115 has been added to your folio.  

| Stage | Result | Latency | MCP | Model | Tokens | Guardrail events |
|---|---|--:|--:|--:|--:|---|
| 1. Context & propensity | favours indoor; top propensity couples_spa_package 87% | 3,119 ms | 2 | 1 | 135 | - |
| 2. Merchandising & pitch | $140 (20% off $175), floor $95, P(accept) 75% | 3,891 ms | 4 | 1 | 1160 | BUFFER_HOLDBACK |
| 3. Policy gateway | ALLOWED | 0.0 ms | 0 | 0 | 0 | - |
| 5. Negotiation & fulfilment | COUNTER_OFFER -> NEGOTIATING | 4,675 ms | 0 | 1 | 107 | COUNTER_BELOW_FLOOR |
| 5. Negotiation & fulfilment | ACCEPT -> ACCEPTED, charged $115 | 2,433 ms | 3 | 1 | 97 | - |

**Outcome ACCEPTED** · revenue $115 · margin $58 · discount $60 · 14.1 s total

![Flow A · Pre-arrival pivot and negotiation](outputs/screenshots/09_tab7_flow_pre_arrival.png)

### Flow B · In-stay offer with perk deduplication and quiet hours

Included perks are stripped, the message waits for 08:05, then the guest books.

```mermaid
flowchart LR
    context_node["1. Context<br/>2 runs, avg 4,104 ms<br/>4 MCP, 2 model calls<br/>0 guardrail events"]
    merchandising_node["2. Price + pitch<br/>2 runs, avg 4,729 ms<br/>6 MCP, 2 model calls<br/>6 guardrail events"]
    gateway_node["3. Gateway<br/>2 runs, avg 0.6 ms<br/>0 MCP, 0 model calls<br/>2 guardrail events"]
    quiet_hours_release["4. Release 08:05<br/>2 runs, avg 1.5 ms<br/>0 MCP, 0 model calls<br/>0 guardrail events"]
    negotiation_node["5. Negotiate<br/>3 runs, avg 2,413 ms<br/>4 MCP, 3 model calls<br/>0 guardrail events"]
    context_node --> merchandising_node
    merchandising_node --> gateway_node
    gateway_node --> quiet_hours_release
    quiet_hours_release --> negotiation_node
    negotiation_node --> done(["Book + folio"])
```

#### B1. Platinum guest at 22:15: Daniel Okafor (`RES-1002`)

> **Concierge** (22:15): Dear Daniel, enjoy a luxurious Chef's Tasting Dinner at Azure Cove Resort with a seven-course seasonal menu, chef's table seating, and wine pairing. For $96, reply YES to reserve your spot.  
> **Guest** (08:05): YES  
> **Concierge** (08:05): Done! Chef's Tasting Dinner is booked and $96 has been added to your folio.  

| Stage | Result | Latency | MCP | Model | Tokens | Guardrail events |
|---|---|--:|--:|--:|--:|---|
| 1. Context & propensity | favours outdoor; top propensity chef_tasting_dinner 88% | 3,073 ms | 2 | 1 | 115 | - |
| 2. Merchandising & pitch | $96 (20% off $120), floor $87, P(accept) 88%; 2 perk(s) stripped | 4,996 ms | 3 | 1 | 817 | BUFFER_HOLDBACK, PERK_DEDUPLICATED |
| 3. Policy gateway | QUIET_HOURS_DEFERRED | 0.5 ms | 0 | 0 | 0 | QUIET_HOURS_DEFERRED |
| 4. Quiet-hours release | SENT at 08:05 | 1.5 ms | 0 | 0 | 0 | - |
| 5. Negotiation & fulfilment | ACCEPT -> ACCEPTED, charged $96 | 2,358 ms | 2 | 1 | 85 | - |

**Outcome ACCEPTED** · revenue $96 · margin $44 · discount $24 · 10.4 s total

#### B2. Diamond guest asks a question first: Lucas Berg (`RES-1005`)

> **Concierge** (21:30): Hi Lucas, enjoy a Chef's Tasting Dinner at Azure Cove Resort with a seven-course seasonal menu, chef's table seating, and wine pairing. Total price: $96. Reply YES to book.  
> **Guest** (08:05): Is the table inside or outside?  
> **Concierge** (08:05): Here is what's included: seven-course seasonal menu; chef's table seating; wine pairing. For anything else, the front desk can confirm. It's $96; reply YES to book or NO to pass.  
> **Guest** (08:05): YES  
> **Concierge** (08:05): Done! Chef's Tasting Dinner is booked and $96 has been added to your folio.  

| Stage | Result | Latency | MCP | Model | Tokens | Guardrail events |
|---|---|--:|--:|--:|--:|---|
| 1. Context & propensity | favours outdoor; top propensity chef_tasting_dinner 87% | 5,135 ms | 2 | 1 | 136 | - |
| 2. Merchandising & pitch | $96 (20% off $120), floor $87, P(accept) 87%; 2 perk(s) stripped | 4,462 ms | 3 | 1 | 797 | BUFFER_HOLDBACK, PERK_DEDUPLICATED |
| 3. Policy gateway | QUIET_HOURS_DEFERRED | 0.6 ms | 0 | 0 | 0 | QUIET_HOURS_DEFERRED |
| 4. Quiet-hours release | SENT at 08:05 | 1.5 ms | 0 | 0 | 0 | - |
| 5. Negotiation & fulfilment | INQUIRY -> NEGOTIATING | 2,483 ms | 0 | 1 | 98 | - |
| 5. Negotiation & fulfilment | ACCEPT -> ACCEPTED, charged $96 | 2,398 ms | 2 | 1 | 91 | - |

**Outcome ACCEPTED** · revenue $96 · margin $44 · discount $24 · 14.5 s total

![Flow B · In-stay offer with perk deduplication and quiet hours](outputs/screenshots/10_tab7_flow_in_stay.png)

### Flow C · Guardrail stops

The system decides not to message the guest.

```mermaid
flowchart LR
    context_node["1. Context<br/>3 runs, avg 3,385 ms<br/>6 MCP, 3 model calls<br/>0 guardrail events"]
    merchandising_node["2. Price + pitch<br/>3 runs, avg 5,602 ms<br/>12 MCP, 3 model calls<br/>9 guardrail events"]
    gateway_node["3. Gateway<br/>3 runs, avg 0.4 ms<br/>0 MCP, 0 model calls<br/>2 guardrail events"]
    negotiation_node["5. Negotiate<br/>1 runs, avg 2,432 ms<br/>0 MCP, 1 model calls<br/>0 guardrail events"]
    context_node --> merchandising_node
    merchandising_node --> gateway_node
    gateway_node --> negotiation_node
    negotiation_node --> done(["Blocked: no message"])
```

#### C1. Fatigue cap already reached: Priya Nair (`RES-1003`)

> No message was sent.

| Stage | Result | Latency | MCP | Model | Tokens | Guardrail events |
|---|---|--:|--:|--:|--:|---|
| 1. Context & propensity | favours indoor; top propensity couples_spa_package 88% | 3,305 ms | 2 | 1 | 140 | - |
| 2. Merchandising & pitch | $140 (20% off $175), floor $95, P(accept) 68% | 6,118 ms | 4 | 1 | 1181 | BUFFER_HOLDBACK |
| 3. Policy gateway | FATIGUE_CAP_BLOCKED | 0.5 ms | 0 | 0 | 0 | FATIGUE_CAP_BLOCKED |

**Outcome BLOCKED** · revenue $0 · margin $0 · discount $0 · 9.4 s total

#### C2. Guest opts out, next offer is stopped: Sofia Marin (`RES-1006`)

> **Concierge** (11:00): Hi Sofia, welcome to Azure Cove Resort! Enjoy a Couples Spa Ritual & Ocean Suite Upgrade for $140. Reply YES to book your stay.  
> **Guest** (11:00): STOP  
> **Concierge** (11:00): You're unsubscribed. We won't send more offers.  

| Stage | Result | Latency | MCP | Model | Tokens | Guardrail events |
|---|---|--:|--:|--:|--:|---|
| 1. Context & propensity | favours indoor; top propensity couples_spa_package 80% | 3,297 ms | 2 | 1 | 140 | - |
| 2. Merchandising & pitch | $140 (20% off $175), floor $95, P(accept) 69% | 4,122 ms | 4 | 1 | 1180 | BUFFER_HOLDBACK |
| 3. Policy gateway | ALLOWED | 0.0 ms | 0 | 0 | 0 | - |
| 5. Negotiation & fulfilment | DECLINE -> DECLINED | 2,432 ms | 0 | 1 | 95 | - |
| 1. Context & propensity | favours indoor; top propensity couples_spa_package 80% | 3,553 ms | 2 | 1 | 151 | - |
| 2. Merchandising & pitch | $140 (20% off $175), floor $95, P(accept) 69% | 6,566 ms | 4 | 1 | 1206 | BUFFER_HOLDBACK |
| 3. Policy gateway | OPT_OUT_BLOCKED | 0.7 ms | 0 | 0 | 0 | OPT_OUT_BLOCKED |

**Outcome BLOCKED** · revenue $0 · margin $0 · discount $0 · 20.0 s total

![Flow C · Guardrail stops](outputs/screenshots/11_tab7_flow_guardrail.png)

### Overall metrics

| Metric | Value |
|---|--:|
| Examples ending as expected | 6 / 6 |
| Offers delivered | 5 |
| Accepted (share of delivered) | 4 (80%) |
| Revenue posted | $422 |
| Gross margin | $204 |
| Discount given | $168 |
| Average time per example | 13.0 s |
| MCP tool calls | 50 |
| Model calls | 21 |
| Model time | 68.9 s |
| Tokens | 9,113 |
| Guardrail events | 26 |

| By flow | Delivered | Accepted | Revenue | Margin | Avg time | Guardrail events |
|---|--:|--:|--:|--:|--:|--:|
| Flow A · Pre-arrival pivot and negotiation | 2 | 2 | $230 | $116 | 11.9 s | 7 |
| Flow B · In-stay offer with perk deduplication and quiet hours | 2 | 2 | $192 | $88 | 12.5 s | 8 |
| Flow C · Guardrail stops | 1 | 0 | $0 | $0 | 14.7 s | 11 |

| By stage | Runs | Avg latency | Max latency | MCP | Model | Tokens | Guardrail events |
|---|--:|--:|--:|--:|--:|--:|--:|
| 1. Context & propensity | 7 | 3,486 ms | 5,135 ms | 14 | 7 | 934 | 0 |
| 2. Merchandising & pitch | 7 | 4,908 ms | 6,566 ms | 26 | 7 | 7503 | 21 |
| 3. Policy gateway | 7 | 0.3 ms | 0.7 ms | 0 | 0 | 0 | 4 |
| 4. Quiet-hours release | 2 | 1.5 ms | 1.5 ms | 0 | 0 | 0 | 0 |
| 5. Negotiation & fulfilment | 7 | 2,747 ms | 4,675 ms | 10 | 7 | 676 | 1 |

| Guardrail event | Count |
|---|--:|
| `BUFFER_HOLDBACK` | 17 |
| `PERK_DEDUPLICATED` | 4 |
| `QUIET_HOURS_DEFERRED` | 2 |
| `COUNTER_BELOW_FLOOR` | 1 |
| `FATIGUE_CAP_BLOCKED` | 1 |
| `OPT_OUT_BLOCKED` | 1 |

![Overall metrics](outputs/screenshots/12_tab7_flow_overall.png)

## Presentation

`presentation/` holds the slide deck (flows, scenarios, metrics, model comparison, glossary), a high-level
[end-to-end walkthrough](presentation/END_TO_END_FLOW.md) and the model benchmark that feeds them.

## Screenshots

<details><summary>Flask Swagger UI</summary>

![Flask Swagger UI](outputs/screenshots/01_flask_swagger.png)

</details>

<details><summary>Chat: flow 1</summary>

![Chat: flow 1](outputs/screenshots/02_tab1_chat_flow1.png)

</details>

<details><summary>Chat: flow 2</summary>

![Chat: flow 2](outputs/screenshots/03_tab1_chat_flow2.png)

</details>

<details><summary>Simulator</summary>

![Simulator](outputs/screenshots/04_tab2_simulator.png)

</details>

<details><summary>Guardrails</summary>

![Guardrails](outputs/screenshots/05_tab3_guardrails.png)

</details>

<details><summary>Execution trace</summary>

![Execution trace](outputs/screenshots/07_tab4_trace.png)

</details>

<details><summary>Pricing lab</summary>

![Pricing lab](outputs/screenshots/06_tab5_pricing_lab.png)

</details>

<details><summary>Outputs gallery</summary>

![Outputs gallery](outputs/screenshots/08_tab6_gallery.png)

</details>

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
curl -X POST $B/flows/run            # six end-to-end examples with metrics
curl $B/flows                        # last report
curl -X POST $B/demo/advance-clock -H "Content-Type: application/json" -d '{"reservation_id":"RES-1002"}'
curl -X POST $B/demo/reset -H "Content-Type: application/json" -d '{}'
```

## Guardrails
- **Perk deduplication:** `perks` in the YAML, logged as `PERK_DEDUPLICATED`.
- **10% holdback:** `max(0, available - ceil(total * 0.10))`, logged as `BUFFER_HOLDBACK`.
- **Fatigue cap:** no proactive message once 2 have been sent. **Quiet hours:** 21:00-08:00, released 08:05.
  Replies to a guest's own message are not limited.
- **Guest questions** are answered from the catalogue only; anything else is referred to the front desk.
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
| `screenshots/` | Swagger UI, all seven Streamlit tabs and each flow view |
| `logs/` | `pipeline_execution.log`, `ml_training_metrics.json`, `guardrail_audit.csv`, `vlm_chart_audit.json`, `e2e_chat_transcripts.json`, `flow_metrics.json` |
