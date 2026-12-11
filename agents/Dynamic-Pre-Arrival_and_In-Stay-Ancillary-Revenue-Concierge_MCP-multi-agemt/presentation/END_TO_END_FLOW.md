# End-to-end flow: high-level documentation

The concierge decides **what** to offer a hotel guest, **whether** it may contact them, and **when** money moves.
It is a local demonstration: data is synthetic, property systems are mocks and no real message is sent.

## The flow

```mermaid
flowchart LR
    T["Trigger<br/>pre-arrival, in-stay, weather change"] --> C["1. Context<br/>reservation, forecast, propensity"]
    C --> M["2. Merchandising<br/>perks, stock, price, pitch"]
    M --> G{"3. Policy gateway"}
    G -- allowed --> W(["Wait for guest"])
    G -- quiet hours --> R["4. Release at 08:05"] --> W
    G -- cap or opt-out --> X["Stop and audit"]
    W --> N["5. Negotiation<br/>intent, floor, consent"]
    N -- counter or question --> W
    N -- yes --> F["Book and post to folio"]
    N -- no --> E["Close politely"]
```

| Stage | What goes in | What comes out | Who decides |
|---|---|---|---|
| 1. Context | Reservation, loyalty tier, rate code, forecast, events | Propensity scores and a short summary | XGBoost; the language model summarises |
| 2. Merchandising | Eligible bundles, inventory | One priced bundle and its message | Rules and optimiser; the model writes the words |
| 3. Policy gateway | Message count, local time, opt-out | Send, defer or block | Rules only |
| 4. Release | Held message | Delivered message | Rules only |
| 5. Negotiation | Guest reply | Booking, folio line, counter or answer | Code decides consent and price |

## Components

| Component | Role |
|---|---|
| Streamlit app (7 tabs) | Chat, simulator, guardrails, trace, pricing lab, outputs, end-to-end flows |
| Flask API | Owns the graph, sessions and inventory; Swagger at `/apidocs` |
| LangGraph | Runs the stages and pauses for the guest's reply |
| MCP servers | `mcp-pms` (guest, folio, rooms), `mcp-pos-spa` (spa, dining, cabana), `mcp-pricing-ml` (scores, price) |
| Policy gateway | Logs every tool call; enforces quiet hours, message cap and opt-out |
| Qwen3-VL (local) | Reads property cards, writes copy, classifies replies, audits charts |
| XGBoost | Four propensity models |

## The three example flows

| Flow | Story | Result |
|---|---|---|
| A. Pre-arrival | Rain forecast; indoor bundle; guest negotiates | Booked at $115, above the $95 floor |
| B. In-stay | Free perks removed; late-night message held; guest books | Booked at $96 |
| C. Guardrail stops | Message cap reached, or guest replies STOP | Nothing further is sent |

## Rules that always hold

- Never price below the margin floor.
- Never charge without clear consent from the guest's own words (or a counter-offer at or above the floor).
- Never sell what the guest already receives free.
- Never sell the 10% of inventory held for walk-ins.
- Never send proactive messages at night, beyond two per stay, or after an opt-out.
- If the language model is unavailable, rules and templates keep the flow running.

## More detail

- Slides: `Ancillary_Concierge_End_to_End.pptx` (scenarios, metrics, model comparison, glossary)
- Setup, API and measured figures: [`../README.md`](../README.md)
- Raw benchmark results: `data/llm_comparison.json`, `data/ml_comparison.json`
