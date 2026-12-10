# End-to-end flow, high level

## What the system does
It offers a resort guest one relevant paid extra (room upgrade, spa, dinner, cabana or late
checkout) before arrival or during the stay, by SMS/MMS, and posts the charge only after a clear yes.

## Flow

```mermaid
flowchart TD
    S([T-48h trigger or in-stay event]) --> N1
    N1[1 Gather context<br/>PMS, POS/Spa, Weather MCP servers] --> N2
    N2[2 Pivot and price<br/>rules + XGBoost + margin optimizer] -- nothing eligible --> NO([NO_OFFER])
    N2 --> N3[3 Visual pitch<br/>Qwen3-VL reads the image]
    N3 --> N4[4 Guardrail audit<br/>pure Python] -- any failure --> BL([BLOCKED])
    N4 --> N5[5 Dispatch and pause<br/>LangGraph interrupt]
    N5 --> N6[6 Parse reply and fulfil]
    N6 -- question --> N5
    N6 --> END([ACCEPTED / DECLINED / EXPIRED / OPTED_OUT])
```

## Stage by stage

| Stage | Input | Decided by | Output | What can stop it |
|---|---|---|---|---|
| 1 Gather context | reservation id | MCP tools | guest, perks, forecast, events, upgrades, slots | unknown reservation |
| 2 Pivot and price | context | rules, XGBoost, optimizer | one winning offer with a signed price | nothing eligible |
| 3 Visual pitch | offer image and facts | Qwen3-VL | observations and SMS | model offline (503) |
| 4 Guardrail audit | SMS and price | Python only | pass or block | any failed check |
| 5 Dispatch and pause | approved SMS | SQLite checkpoint | offer `SENT` | - |
| 6 Reply and fulfil | guest SMS | Qwen3-VL, keyword rules | folio charge or close | sold out, expired, no consent |

## Who is allowed to decide what
- The **model** writes words and reads replies. It never sets a price and cannot send or charge by itself.
- The **price** comes from the optimizer and is locked with an HMAC token.
- **Consent** needs a plain yes: a model `CONFIRM` on any other wording only asks the guest to reply `YES`.
- The **guardrail** is deterministic code and has the last word before dispatch.
- The **charge** happens in one database transaction, once per offer.

## Components
Streamlit UI -> Flask API (Swagger) -> LangGraph (SQLite checkpoints) -> four FastMCP servers and a
locally served vision-language model. All data is synthetic and no SMS leaves the machine.
