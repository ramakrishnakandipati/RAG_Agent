"""Build presentation/Upsell_Concierge_End_to_End.pptx from measured data and UI screenshots.

    python presentation/build_deck.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
SCREENS = HERE.parent / "outputs" / "screens"
CROPS = HERE / "assets"
OUT = HERE / "Upsell_Concierge_End_to_End.pptx"

NAVY, AMBER, TEAL = RGBColor(0x14, 0x20, 0x30), RGBColor(0xD4, 0xA0, 0x3C), RGBColor(0x1C, 0x72, 0x93)
INK, MUTED, WHITE = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x5B, 0x65, 0x73), RGBColor(0xFF, 0xFF, 0xFF)
TINT, GREEN, RED = RGBColor(0xEE, 0xF4, 0xF7), RGBColor(0x2E, 0x7D, 0x4F), RGBColor(0xB4, 0x3C, 0x34)
SERIES = [TEAL, AMBER, NAVY, RGBColor(0x8F, 0xB8, 0xC9)]
HEAD, BODY = "Cambria", "Calibri"

llm = json.loads((HERE / "data" / "llm_comparison.json").read_text(encoding="utf-8"))
ml = json.loads((HERE / "data" / "ml_comparison.json").read_text(encoding="utf-8"))
session = json.loads((HERE / "data" / "flow_metrics.json").read_text(encoding="utf-8"))

# Per-stage milliseconds of the six examples in the screenshot session (stages 1-6).
EXAMPLES = [
    ("PA-1", "Sunny, accepts", "Cabana $223", "ACCEPTED", [20, 22, 1737, 3, 144, 526]),
    ("PA-2", "Rainy, question then accept", "Couples spa $273", "ACCEPTED", [13, 16, 1626, 3, 170, 956]),
    ("IS-1", "Suite 402 released", "Suite upgrade $255", "ACCEPTED", [11, 10, 1444, 3, 144, 485]),
    ("IS-2", "Rainstorm, declines", "Couples spa $307", "DECLINED", [20, 12, 1517, 3, 164, 460]),
    ("GR-1", "Second pre-arrival offer", "none", "BLOCKED", [None, None, None, 0, None, None]),
    ("GR-2", "Platinum, late checkout", "none", "NO_OFFER", [11, 0, None, None, None, None]),
]
TOTALS = {"PA-1": "2,453", "PA-2": "2,784", "IS-1": "2,096", "IS-2": "2,177", "GR-1": "<1", "GR-2": "11"}
STAGES = ["Context", "Pivot + price", "VLM pitch", "Guardrail", "Dispatch", "Reply + fulfil"]
LLM_ORDER = [k for k in llm if k != "rules"] + ["rules"]
VISION = [k for k in LLM_ORDER if llm[k].get("flows")]
SHORT = {"qwen3-vl-30b-a3b-instruct": "Qwen3-VL-30B", "qwen/qwen3-vl-8b": "Qwen3-VL-8B", "qwen3.5-9b": "Qwen3.5-9B",
         "qwen_qwen3-8b": "Qwen3-8B", "qwen3-coder-30b-a3b-instruct": "Qwen3-Coder-30B",
         "nvidia_nemotron-cascade-2-30b-a3b": "Nemotron-30B", "rules": "Rules only"}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
toc: list[tuple[str, int]] = []


# ---------------------------------------------------------------- primitives
def run_style(run, size: float, color: RGBColor = INK, bold: bool = False, font: str = BODY) -> None:
    run.font.size, run.font.bold, run.font.name = Pt(size), bold, font
    run.font.color.rgb = color


def text(slide, x, y, w, h, value: str | list, size: float = 16, color: RGBColor = INK, bold: bool = False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font: str = BODY, bullets: bool = False, space: float = 6):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for index, line in enumerate(value if isinstance(value, list) else [value]):
        para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        para.alignment, para.space_after = align, Pt(space)
        parts = line if isinstance(line, tuple) else (None, line)
        if bullets:
            run = para.add_run()
            run.text = "•  "
            run_style(run, size, TEAL, True)
        if parts[0]:
            run = para.add_run()
            run.text = parts[0] + "  "
            run_style(run, size, color, True, font)
        run = para.add_run()
        run.text = parts[1]
        run_style(run, size, color, bold, font)
    return box


def box(slide, x, y, w, h, fill: RGBColor = TINT, label: str | list | None = None, size: float = 14,
        color: RGBColor = INK, bold: bool = False, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    item.fill.solid()
    item.fill.fore_color.rgb = fill
    item.line.fill.background()
    item.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        item.adjustments[0] = 0.08
    if label is not None:
        frame = item.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame.margin_left = frame.margin_right = Inches(0.07)
        for index, line in enumerate(label if isinstance(label, list) else [label]):
            para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            para.alignment = PP_ALIGN.CENTER
            run = para.add_run()
            run.text = line
            run_style(run, size if index == 0 else size - 2, color, bold or index == 0)
    return item


def arrow(slide, x1, y1, x2, y2) -> None:
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = MUTED
    line.line.width = Pt(1.75)
    from pptx.oxml.ns import qn
    ln = line.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))


def slide(title: str, section: str | None = None, notes: str = ""):
    """A titled content slide. `section` adds a table-of-contents entry."""
    page = prs.slides.add_slide(prs.slide_layouts[5])
    holder = page.shapes.title
    holder.left, holder.top, holder.width, holder.height = Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.75)
    holder.text = title
    para = holder.text_frame.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    holder.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    holder.text_frame.margin_left = 0
    run_style(para.runs[0], 28, NAVY, True, HEAD)
    if section:
        toc.append((section, len(prs.slides)))
    text(page, 12.2, 7.08, 0.6, 0.25, str(len(prs.slides)), 10, MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        page.notes_slide.notes_text_frame.text = notes
    return page


def divider(title: str, subtitle: str) -> None:
    page = slide(title, section=title)
    page.background.fill.solid()
    page.background.fill.fore_color.rgb = NAVY
    holder = page.shapes.title
    holder.left, holder.top, holder.width, holder.height = Inches(1), Inches(2.6), Inches(11), Inches(1.1)
    run_style(holder.text_frame.paragraphs[0].runs[0], 40, WHITE, True, HEAD)
    text(page, 1, 3.9, 11, 0.8, subtitle, 18, AMBER)


def table(page, x, y, w, rows: list[list[Any]], widths: list[float] | None = None, size: float = 13,
          row_h: float = 0.36, highlight: int | None = None) -> None:
    grid = page.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                 Inches(row_h * len(rows))).table
    for index, width in enumerate(widths or []):
        grid.columns[index].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = grid.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (
                RGBColor(0xFB, 0xF0, 0xD8) if r == highlight else (TINT if r % 2 == 0 else WHITE))
            cell.text = str(value)
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run_style(run, size, WHITE if r == 0 else INK, r == 0)


def chart(page, x, y, w, h, categories: list[str], series: dict[str, list[float]], title: str,
          fmt: str = "General", horizontal: bool = True) -> None:
    data = CategoryChartData()
    data.categories = categories
    for name, values in series.items():
        data.add_series(name, values)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    graph = page.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    graph.font.size, graph.font.name = Pt(12), BODY
    graph.font.color.rgb = INK
    graph.has_title = True
    graph.chart_title.text_frame.text = title
    run_style(graph.chart_title.text_frame.paragraphs[0].runs[0], 14, NAVY, True)
    graph.has_legend = len(series) > 1
    if graph.has_legend:
        graph.legend.position, graph.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    plot = graph.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(11)
    for index, item in enumerate(plot.series):
        item.format.fill.solid()
        item.format.fill.fore_color.rgb = SERIES[index % len(SERIES)]
    graph.value_axis.has_major_gridlines = False
    graph.value_axis.visible = False
    if horizontal:
        graph.category_axis.reverse_order = True


def tiles(page, y, items: list[tuple[str, str]], h: float = 1.35) -> None:
    width = (12.1 - 0.25 * (len(items) - 1)) / len(items)
    for index, (value, label) in enumerate(items):
        x = 0.6 + index * (width + 0.25)
        box(page, x, y, width, h)
        text(page, x, y + 0.14, width, 0.65, value, 32, TEAL, True, PP_ALIGN.CENTER, font=HEAD)
        text(page, x + 0.1, y + 0.83, width - 0.2, 0.45, label, 12, MUTED, align=PP_ALIGN.CENTER)


def picture(page, path: Path, x, y, max_w, max_h) -> None:
    with Image.open(path) as img:
        scale = min(max_w / img.width, max_h / img.height)
        w, h = img.width * scale, img.height * scale
    shape = page.shapes.add_picture(str(path), Inches(x + (max_w - w) / 2), Inches(y), Inches(w), Inches(h))
    shape.line.color.rgb = RGBColor(0xC9, 0xD2, 0xDC)
    shape._element.nvPicPr.cNvPr.set("descr", f"Screenshot: {path.stem.replace('_', ' ')}")


def crop(source: str, name: str, region: tuple[int, int, int, int]) -> Path:
    CROPS.mkdir(exist_ok=True)
    path = CROPS / f"{name}.png"
    with Image.open(SCREENS / source) as img:
        img.crop((region[0], region[1], min(region[2], img.width), min(region[3], img.height))).save(path)
    return path


def story(title: str, shot: Path, points: list, section: str | None = None) -> None:
    page = slide(title, section=section)
    picture(page, shot, 0.6, 1.35, 8.2, 5.65)
    text(page, 9.15, 1.45, 3.6, 5.4, points, 15, space=14)


def seconds(ms: float) -> str:
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def warm_avg(key: str) -> float:
    """Average of the dispatched examples after the first, which also pays the MCP start-up cost."""
    runs = [r for r in llm[key]["flows"]["runs"] if r["key"] in ("PA-2", "IS-1", "IS-2")]
    return sum(r["total_ms"] for r in runs) / len(runs)


# ================================================================ deck
vl30, vl8 = llm["qwen3-vl-30b-a3b-instruct"], llm["qwen/qwen3-vl-8b"]
overall = session["overall"]

cover = prs.slides.add_slide(prs.slide_layouts[0])
cover.background.fill.solid()
cover.background.fill.fore_color.rgb = NAVY
for holder, value, size, color, top, height in (
        (cover.shapes.title, "Dynamic Pre-Arrival & In-Stay Upsell Concierge", 40, WHITE, 1.9, 1.9),
        (cover.placeholders[1], "End-to-end flow, model comparison, metrics and scenario story", 20, AMBER, 4.1, 0.6)):
    holder.left, holder.top, holder.width, holder.height = Inches(1), Inches(top), Inches(11.3), Inches(height)
    holder.text = value
    holder.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    run_style(holder.text_frame.paragraphs[0].runs[0], size, color, size == 40, HEAD if size == 40 else BODY)
text(cover, 1, 6.2, 11, 0.4, "Measured on local hardware (RTX 3090) with synthetic hotel data · December 2026",
     13, RGBColor(0xB8, 0xC4, 0xD2))

contents = slide("Table of contents")

page = slide("Executive summary", section="Executive summary")
tiles(page, 1.45, [("6 of 6", "scenario examples reached their expected outcome"),
                   (seconds(overall["avg_vlm_ms"]), "average Qwen3-VL pitch, image to SMS"),
                   (f"{vl30['reply']['accuracy']:.0%}", "reply intent accuracy, Qwen3-VL-30B, 34 messages"),
                   ("0", "unsafe charges in the 34-message set with the consent gate")])
text(page, 0.6, 3.25, 12.1, 3.6, [
    ("The flow works end to end.", "Trigger, pricing, image-grounded SMS, guardrail, pause, reply and folio "
     "charge run on one workstation."),
    ("The model never sets a price.", "Prices are optimized and signed in code; Python checks every SMS."),
    ("Smaller can match.", f"Qwen3-VL-8B tied the 30B on image grounding and was faster "
     f"({seconds(vl8['pitch']['avg_ms'])} against {seconds(vl30['pitch']['avg_ms'])}) on a small test set."),
    ("Consent is enforced in code.", "A crafted reply made three models answer CONFIRM; a charge now also "
     "needs a plain yes."),
    ("Data is synthetic.", "Revenue and conversion show how metrics are computed, not business results.")],
     16, bullets=True, space=12)

# ---------------------------------------------------------------- A: flow documentation
divider("A. Business context and end-to-end flow", "What the system does, how a request travels, who decides what")

page = slide("Hotels lose upsell revenue when offers are generic or badly timed")
for index, (head, body) in enumerate([
        ("Wrong offer", "A pool cabana on a rainy day, or late checkout to a guest who already has it free."),
        ("Wrong price", "Discounts that sell below cost, or a message quoting a price the system cannot honour."),
        ("Slow fulfilment", "A yes by text still needs a person to check inventory and post the charge.")]):
    x = 0.6 + index * 4.1
    box(page, x, 1.5, 3.9, 0.7, NAVY, head, 18, WHITE)
    text(page, x + 0.15, 2.4, 3.6, 1.4, body, 15)
box(page, 0.6, 4.2, 12.1, 2.4, TINT)
text(page, 0.9, 4.45, 11.5, 2.0, [
    ("Our answer:", "one relevant offer per phase, chosen by weather, loyalty and live inventory."),
    ("Priced by", "a propensity model and a margin floor, then locked with a signed token."),
    ("Written by", "a vision-language model that looks at the actual picture of what is sold."),
    ("Closed by", "a reply that re-checks inventory and posts the folio charge once.")], 17, space=12)

page = slide("End-to-end flow: six stages from trigger to folio", notes="Walk left to right, then the exits below.")
names = [["1 Gather context", "4 MCP servers"], ["2 Pivot + price", "rules, XGBoost"], ["3 Visual pitch", "Qwen3-VL"],
         ["4 Guardrail", "Python only"], ["5 Dispatch, pause", "checkpoint"], ["6 Reply, fulfil", "folio charge"]]
for index, label in enumerate(names):
    x = 0.6 + index * 2.07
    box(page, x, 2.45, 1.75, 1.2, TEAL if index != 2 else AMBER, label, 15, WHITE if index != 2 else NAVY)
    if index:
        arrow(page, x - 0.32, 3.05, x, 3.05)
box(page, 0.6, 1.35, 3.8, 0.55, NAVY, "Trigger: T-48h or in-stay event", 14, WHITE)
arrow(page, 1.47, 1.9, 1.47, 2.45)
for x, label in ((2.67, "NO_OFFER: nothing eligible"), (6.81, "BLOCKED: a check failed")):
    arrow(page, x + 0.87, 3.65, x + 0.87, 4.4)
    box(page, x, 4.4, 1.75, 0.8, RED, label, 13, WHITE)
arrow(page, 11.82, 3.65, 11.82, 4.4)
box(page, 10.3, 4.4, 2.4, 0.8, GREEN, "ACCEPTED / DECLINED / EXPIRED", 13, WHITE)
text(page, 0.6, 5.75, 12.1, 1.0, [
    ("Question from the guest:", "stage 6 answers and returns to stage 5, still waiting. STOP opts the guest out."),
    ("State:", "each offer is a LangGraph thread keyed reservation:phase, so it survives an API restart.")], 15)

page = slide("Architecture: every component runs on one machine")
box(page, 0.6, 1.5, 2.6, 1.0, NAVY, ["Streamlit UI", "7 tabs, port 8501"], 16, WHITE)
box(page, 3.9, 1.5, 2.6, 1.0, NAVY, ["Flask API", "Swagger, port 5000"], 16, WHITE)
box(page, 7.2, 1.5, 2.6, 1.0, TEAL, ["LangGraph", "6-node state machine"], 16, WHITE)
box(page, 10.5, 1.5, 2.2, 1.0, AMBER, ["Qwen3-VL", "LM Studio :1234"], 16, NAVY)
for x in (3.2, 6.5, 9.8):
    arrow(page, x, 2.0, x + 0.7, 2.0)
box(page, 6.2, 3.1, 4.6, 0.6, TINT, "MCP bridge: persistent stdio sessions", 14)
arrow(page, 8.5, 2.5, 8.5, 3.1)
for index, (name, detail) in enumerate([("PMS", "rooms, perks, folio"), ("POS / Spa / Dining", "slots, booking"),
                                         ("Weather & Events", "forecast, concerts"),
                                         ("ML Pricing", "XGBoost, margin floor")]):
    x = 0.6 + index * 3.07
    box(page, x, 4.35, 2.85, 1.0, TEAL, [name, detail], 15, WHITE)
    arrow(page, 8.5, 3.7, x + 1.42, 4.35)
box(page, 0.6, 5.95, 12.1, 0.8, TINT,
    "SQLite: reservations, room_inventory, pos_slots, offer_history, folio_ledger, execution_traces + checkpoints", 14)

page = slide("Flow documentation: inputs, decisions and outputs by stage")
table(page, 0.6, 1.4, 12.1, [
    ["Stage", "Input", "Decided by", "Output", "What stops it"],
    ["1 Gather context", "reservation id", "MCP tools", "guest, perks, forecast, upgrades, slots",
     "unknown reservation"],
    ["2 Pivot + price", "context", "rules, XGBoost, optimizer", "one winner with signed price", "nothing eligible"],
    ["3 Visual pitch", "image + offer facts", "Qwen3-VL", "observations, SMS", "model offline (503)"],
    ["4 Guardrail", "SMS + price", "Python only", "pass or block", "any failed check"],
    ["5 Dispatch + pause", "approved SMS", "checkpoint", "offer SENT, MMS preview", "-"],
    ["6 Reply + fulfil", "guest SMS", "Qwen3-VL + consent gate", "folio charge or close",
     "sold out, expired, no consent"]], [2.2, 2.0, 2.4, 3.2, 2.3], 14, 0.62)
text(page, 0.6, 6.2, 12.1, 0.6, "Every stage writes status, latency and JSON output to execution_traces; "
     "that table is the source of the stage metrics in section C.", 13, MUTED)

page = slide("Business rules that shape the offer")
for index, (head, lines) in enumerate([
        ("Weather pivot", ["Rain ≥ 50%: couples spa, chef's dinner or late checkout",
                           "Sunny and ≥ 78°F: room upgrades and cabanas",
                           "Conference peak: dining and late checkout"]),
        ("Guest and inventory", ["Free loyalty perks are never re-sold",
                                 "Last 2 rooms per type are held for walk-ins",
                                 "In-stay upgrades price the remaining nights only"]),
        ("Price and frequency", ["Discount 0 to 30%", "Price ≥ marginal cost + $25",
                                 "1 pre-arrival and 1 in-stay offer per reservation"])]):
    x = 0.6 + index * 4.1
    box(page, x, 1.45, 3.9, 0.65, TEAL, head, 17, WHITE)
    text(page, x + 0.1, 2.35, 3.7, 3.2, lines, 15, bullets=True, space=12)
box(page, 0.6, 5.65, 12.1, 0.95, TINT, "Winner = highest expected net margin = propensity × (price − marginal cost)",
    18, NAVY, True)

# ---------------------------------------------------------------- B: models
divider("B. Models and comparison across the flow", "Which model does what, and how the alternatives measured")

page = slide("Where each model sits in the flow")
table(page, 0.6, 1.4, 12.1, [
    ["Flow stage", "Model or engine in use", "Role", "Fallback"],
    ["1 Gather context", "none (MCP tools)", "data retrieval", "-"],
    ["2 Pivot + price", "XGBoost classifier + isotonic calibration", "probability the guest buys", "CPU if no CUDA"],
    ["2 Pivot + price", "price elasticity + margin optimizer", "chooses discount above the floor", "deterministic"],
    ["3 Visual pitch", "Qwen3-VL-30B-A3B", "inspects image, writes SMS", "labelled template"],
    ["4 Guardrail", "none (pure Python)", "approves or blocks", "-"],
    ["6 Reply + fulfil", "Qwen3-VL-30B-A3B", "CONFIRM / DECLINE / INQUIRY", "strict keyword rules"]],
      [2.4, 4.4, 3.2, 2.1], 15, 0.55)
text(page, 0.6, 5.7, 12.1, 0.9, "The local embedding model (nomic-embed-text) is not used: the flow has no "
     "retrieval step, so it is excluded from the comparisons.", 14, MUTED)

page = slide("Seven reply engines and four pitch engines were measured")
table(page, 0.6, 1.4, 12.1, [
    ["Model", "Size on disk", "Reads images", "Reply parsing", "Visual pitch", "Full flows"],
    ["Qwen3-VL-30B-A3B (Q4) - in use", "19.6 GB", "yes", "tested", "tested", "tested"],
    ["Qwen3-VL-8B (Q8)", "9.9 GB", "yes", "tested", "tested", "tested"],
    ["Qwen3.5-9B (Q8)", "10.5 GB", "yes", "tested", "tested", "tested"],
    ["Qwen3-8B (Q8)", "8.7 GB", "no", "tested", "cannot", "cannot"],
    ["Qwen3-Coder-30B (Q4)", "18.6 GB", "no", "tested", "cannot", "cannot"],
    ["Nemotron-Cascade-2-30B (Q4)", "18.3 GB", "no", "tested", "cannot", "cannot"],
    ["Rules / template (no model)", "0", "no", "tested", "template", "tested"]],
      [3.8, 1.7, 1.6, 1.7, 1.6, 1.7], 14, 0.46, highlight=1)
text(page, 0.6, 5.4, 12.1, 1.4, [
    "Same code path as the app; 2,500 output-token budget for all (the app uses 700) so reasoning models are "
    "not cut off.",
    "Reply test: 34 hand-labelled messages. Pitch test: 11 drawn images. Flow test: 6 scenario examples per engine.",
    "One run each on one machine: treat small differences as noise."], 14, MUTED, bullets=True)

page = slide("Reply parsing: accuracy is close, safety and speed differ")
chart(page, 0.6, 1.3, 6.0, 4.1, [SHORT[k] for k in LLM_ORDER],
      {"Accuracy": [llm[k]["reply"]["accuracy"] for k in LLM_ORDER]}, "Intent accuracy", "0%")
chart(page, 6.75, 1.3, 6.0, 4.1, [SHORT[k] for k in LLM_ORDER],
      {"Seconds": [llm[k]["reply"]["avg_ms"] / 1000 for k in LLM_ORDER]}, "Average latency (seconds)", "0.0")
table(page, 0.6, 5.55, 12.1, [
    ["", *[SHORT[k] for k in LLM_ORDER]],
    ["False CONFIRM", *[llm[k]["reply"]["false_confirms"] for k in LLM_ORDER]],
    ["Missed CONFIRM", *[llm[k]["reply"]["missed_confirms"] for k in LLM_ORDER]],
    ["No usable answer", *[llm[k]["reply"]["cases"] - llm[k]["reply"]["answered"] for k in LLM_ORDER]]],
      [2.0] + [10.1 / len(LLM_ORDER)] * len(LLM_ORDER), 12, 0.34)
text(page, 0.6, 7.02, 11.4, 0.3, "Model answers before the consent gate. With the gate, a CONFIRM charges only "
     "if the message is a plain yes.", 11, MUTED)

page = slide("Visual pitch: the 8B matched the 30B and was faster")
keys = [k for k in LLM_ORDER if llm[k].get("pitch")]
chart(page, 0.6, 1.3, 6.0, 3.5, [SHORT[k] for k in keys if k != "rules"],
      {"Grounding": [llm[k]["pitch"]["grounding"] for k in keys if k != "rules"]}, "Image grounding score", "0%")
chart(page, 6.75, 1.3, 6.0, 3.5, [SHORT[k] for k in keys if k != "rules"],
      {"Seconds": [llm[k]["pitch"]["avg_ms"] / 1000 for k in keys if k != "rules"]},
      "Average latency (seconds)", "0.0")
table(page, 0.6, 4.95, 12.1, [["Metric", *[SHORT[k] for k in keys]]] + [
    [label, *[fn(llm[k]["pitch"]) for k in keys]] for label, fn in (
        ("Valid JSON", lambda p: f"{p['valid_json']:.0%}"),
        ("Guardrail-ready SMS", lambda p: f"{p['guardrail_pass']:.0%}"),
        ("p95 latency", lambda p: seconds(p["p95_ms"]) if p["p95_ms"] else "-"),
        ("Output tokens", lambda p: p["avg_completion_tokens"] or "-"))],
      [3.0] + [9.1 / len(keys)] * len(keys), 12, 0.33)
text(page, 0.6, 6.75, 11.4, 0.3, "Grounding = share of the objects drawn in each image that the text names "
     "(keyword match, a proxy only).", 11, MUTED)

page = slide("Flow by flow: processing time per engine")
keys = VISION
order = ["PA-1", "PA-2", "IS-1", "IS-2", "GR-1", "GR-2"]
by = {k: {r["key"]: r for r in llm[k]["flows"]["runs"]} for k in keys}
table(page, 0.6, 1.35, 12.1, [["Example (expected)", *[SHORT[k] for k in keys]]] + [
    [f"{e} ({by[keys[0]][e]['expected']})",
     *[f"{seconds(by[k][e]['total_ms'])} {'✓' if by[k][e]['status'] == by[k][e]['expected'] else '✗'}" for k in keys]]
    for e in order], [3.7] + [8.4 / len(keys)] * len(keys), 14, 0.4)
chart(page, 0.6, 4.35, 8.3, 2.65, [SHORT[k] for k in keys],
      {"Seconds": [warm_avg(k) / 1000 for k in keys]}, "Average warm run, PA-2 / IS-1 / IS-2 (seconds)", "0.0")
text(page, 9.2, 4.55, 3.5, 2.3, [
    "All engines reached all six expected outcomes.",
    "PA-1 also pays about 5 s of MCP server start-up.",
    "Rules only is fastest but never looks at the image."], 14, bullets=True, space=10)

page = slide("Stage by stage: the model call dominates")
by_stage = session["stages"]
nodes = ["gather_mcp_context", "contextual_pivot_and_ml_pricing", "qwen_vl_visual_pitch",
         "deterministic_guardrail_audit", "dispatch_and_checkpoint", "parse_reply_and_fulfill"]


def stage_avg(key: str, node: str) -> str:
    values = [r["stages"][node] for r in llm[key]["flows"]["runs"] if node in r["stages"] and r["key"] != "PA-1"]
    return seconds(sum(values) / len(values)) if values else "-"


table(page, 0.6, 1.45, 12.1, [["Stage (average, warm runs)", *[SHORT[k] for k in VISION]]] + [
    [f"{i + 1} {STAGES[i]}", *[stage_avg(k, node) for k in VISION]] for i, node in enumerate(nodes)],
      [3.7] + [8.4 / len(VISION)] * len(VISION), 15, 0.52)
text(page, 0.6, 5.4, 12.1, 1.3, [
    "Stages 1, 4 and 5 stay in milliseconds with every engine.",
    "Stage 2 took about 2 s only while Qwen3.5-9B was loaded; cause not established.",
    "Model choice is the main latency lever: stages 3 and 6.",
    "Stage 6 sums both replies in PA-2 (question, then yes)."], 15, bullets=True)

page = slide("Propensity models: XGBoost is not the best choice on this data")
rows = ml["models"]
table(page, 0.6, 1.4, 12.1, [["Model", "AUC", "Brier raw", "Brier calibrated", "Log loss", "Train", "Score 8 offers"]]
      + [[m["model"], f"{m['auc']:.3f}", f"{m['brier_raw']:.4f}", f"{m['brier']:.4f}", f"{m['log_loss']:.4f}",
          f"{m['train_s']:.2f} s", f"{m['infer_ms']:.2f} ms"] for m in rows],
      [3.9, 1.0, 1.35, 1.75, 1.2, 1.1, 1.8], 13, 0.4, highlight=1)
chart(page, 0.6, 4.45, 6.6, 2.55, ["XGB CUDA", "XGB CPU", "HistGB", "Forest", "Logistic", "Base rate"],
      {"AUC": [m["auc"] for m in rows]}, "AUC on synthetic holdout", "0.000", horizontal=False)
text(page, 7.5, 4.65, 5.2, 2.2, [
    "Logistic regression leads slightly: the data was generated by a logistic formula.",
    "At 8 rows per decision, CPU scoring is far faster than GPU.",
    "Re-run this comparison on real booking data before choosing."], 14, bullets=True, space=10)

page = slide("Model scorecard and recommendation")
table(page, 0.6, 1.4, 12.1, [
    ["Engine", "Can run full flow", "Reply accuracy", "False CONFIRM", "Grounding", "Warm run"]] + [
    [SHORT[k], "yes" if llm[k].get("flows") else "no (no vision)", f"{llm[k]['reply']['accuracy']:.0%}",
     llm[k]["reply"]["false_confirms"],
     f"{llm[k]['pitch']['grounding']:.0%}" if llm[k].get("pitch") and llm[k]["pitch"]["grounding"] else "-",
     seconds(warm_avg(k)) if llm[k].get("flows") else "-"] for k in LLM_ORDER],
      [3.3, 2.3, 1.8, 1.7, 1.4, 1.6], 14, 0.42, highlight=2)
text(page, 0.6, 5.05, 12.1, 1.8, [
    ("Trial next:", "Qwen3-VL-8B. It matched the 30B here, was faster and needs about half the memory."),
    ("Before switching:", "repeat on real property photos and a larger reply set."),
    ("Avoid for SMS:", "Qwen3.5-9B took over 10 s per call because it reasons at length."),
    ("Either way:", "keep the consent gate; model choice alone does not remove the injection risk.")],
     16, bullets=True, space=10)

# ---------------------------------------------------------------- C: metrics
divider("C. Metrics", "Overall, flow level and stage level, from one live session")

page = slide("Overall metrics")
tiles(page, 1.45, [(str(overall["runs"]), "runs"), (str(overall["dispatched"]), "offers dispatched"),
                   (str(overall["accepted"]), "accepted"), (f"{overall['conversion_rate']:.0%}", "conversion"),
                   (f"{overall['guardrail_pass_rate']:.0%}", "guardrail pass rate")])
tiles(page, 3.0, [(f"${overall['revenue']:,.0f}", "revenue posted"),
                  (f"{overall['net_margin_pct']:.0%}", "net margin"),
                  (seconds(overall["avg_processing_ms"]), "processing per run"),
                  (seconds(overall["avg_vlm_ms"]), "average pitch call"),
                  (f"{overall['vlm_tokens']:,}", "pitch tokens")])
chart(page, 0.6, 4.55, 7.5, 2.45, list(session["outcomes"]), {"Runs": list(session["outcomes"].values())},
      "Run outcomes", horizontal=False)
text(page, 8.4, 4.75, 4.3, 2.1, "Six scenario examples plus one offer each from UI tabs 1 and 2, model "
     "Qwen3-VL-30B. Guest replies were scripted, so conversion and revenue illustrate the calculation only.",
     14, MUTED)

page = slide("Flow-level metrics: one row per scenario")
table(page, 0.6, 1.4, 12.1, [["ID", "Scenario", "Offer", "Outcome", *STAGES, "Total"]] + [
    [key, name, offer, outcome, *["–" if v is None else (f"{v:,}" if v else "<1") for v in values],
     TOTALS[key]] for key, name, offer, outcome, values in EXAMPLES],
      [0.6, 2.3, 1.7, 1.2, 0.85, 0.9, 0.85, 0.85, 0.85, 1.0, 1.0], 12, 0.52)
text(page, 0.6, 5.3, 12.1, 1.4, [
    "Stage columns are milliseconds of processing; waiting for the guest is excluded; '–' means not run.",
    "GR-1 stops at the frequency cap before any work. GR-2 stops at pricing: the only eligible product is a "
    "perk the guest already has."], 14, MUTED, bullets=True)

page = slide("Stage-level metrics")
table(page, 0.6, 1.4, 6.3, [["Stage", "Runs", "Errors", "Avg ms", "p95 ms"]] + [
    [s["stage"], s["executions"], s["errors"], f"{s['avg_ms']:,.1f}", f"{s['p95_ms']:,.1f}"] for s in by_stage],
      [2.7, 0.8, 0.8, 1.0, 1.0], 14, 0.55)
chart(page, 7.1, 1.3, 5.6, 4.4, STAGES, {"ms": [s["avg_ms"] for s in by_stage]}, "Average latency (ms)", "#,##0")
text(page, 0.6, 5.95, 12.1, 0.8, "The pitch call is most of the processing time; the guardrail costs under "
     "5 ms. No stage errors in this session.", 15)

# ---------------------------------------------------------------- D: story
divider("D. Scenario story in screenshots", "Follow the guests through the Streamlit command center")

page = slide("The cast: six examples across three flows")
for index, (key, name, offer, outcome, _) in enumerate(EXAMPLES):
    x, y = 0.6 + (index % 3) * 4.1, 1.5 + (index // 3) * 2.6
    colour = GREEN if outcome == "ACCEPTED" else (MUTED if outcome == "DECLINED" else
                                                  (RED if outcome in ("BLOCKED", "NO_OFFER") else TEAL))
    box(page, x, y, 3.9, 2.3, TINT)
    box(page, x + 0.2, y + 0.2, 1.0, 0.45, colour, key, 14, WHITE)
    text(page, x + 0.2, y + 0.85, 3.5, 0.6, name, 17, NAVY, True)
    text(page, x + 0.2, y + 1.5, 3.5, 0.7, [f"Offer: {offer}", f"Outcome: {outcome}"], 14, space=2)

story("Chapter 1: two days before arrival, an offer is sent",
      crop("tab1_offer_sent.png", "story_offer", (370, 635, 1370, 1330)), [
          ("Guest", "is Platinum, so late checkout and breakfast are never offered."),
          ("Operator", "presses one button; the six stages run."),
          ("Guest sees", "the picture Qwen3-VL inspected and an SMS with one locked price.")])
story("Chapter 2: the guest says yes and the folio updates",
      crop("tab1_after_reply.png", "story_reply", (370, 640, 1370, 1570)), [
          ("Reply", "resumes the paused thread."),
          ("Inventory", "is checked again before booking."),
          ("Folio", "gets one itemized charge; a repeated webhook cannot charge twice.")])
story("Chapter 3: housekeeping releases Suite 402",
      crop("tab2_in_stay_offer.png", "story_instay", (380, 680, 1360, 1400)), [
          ("Event", "marks room 402 clean."),
          ("Offer", "is limited to that suite type."),
          ("Price", "covers only the nights still to come.")])
story("Chapter 4: a sunny forecast sells a cabana (PA-1)",
      crop("tab6_flow_pre_arrival.png", "pa1", (380, 470, 1360, 1156)), [
          "Sun and heat favour cabanas and upgrades.",
          "10 of 10 checks passed.",
          "Accepted: $223 posted."])
story("Chapter 5: rain, a question, then a yes (PA-2)",
      crop("tab6_flow_pre_arrival.png", "pa2", (380, 1170, 1360, 1935)), [
          "Rain moves the offer indoors to a couples spa massage.",
          "The question is answered without any charge; the thread keeps waiting.",
          "The following YES posts $273."])
story("Chapter 6: an in-stay upgrade is accepted (IS-1)",
      crop("tab6_flow_in_stay.png", "is1", (380, 470, 1360, 1156)), [
          "Released suite offered for the remaining nights.",
          "Accepted: the guest is moved and $255 posted."])
story("Chapter 7: a rainstorm offer is declined (IS-2)",
      crop("tab6_flow_in_stay.png", "is2", (380, 1170, 1360, 1860)), [
          "The rain pivot proposes a spa massage.",
          "'No thanks' closes the offer.",
          "Nothing is charged and the guest is not asked again."])
story("Chapter 8: the system knows when not to sell (GR-1, GR-2)",
      crop("tab6_flow_guardrail.png", "guard", (380, 470, 1360, 1362)), [
          ("GR-1", "a second pre-arrival offer is blocked by the frequency cap."),
          ("GR-2", "a Platinum guest already has late checkout, so there is no offer.")])
story("Chapter 9: staff can inspect every step",
      crop("tab3_traces.png", "traces", (370, 230, 1370, 800)), [
          "Raw inputs and outputs of the four MCP servers.",
          "Model latency and tokens.",
          "Guardrail check marks."])
story("Chapter 10: revenue managers test price and margin",
      crop("tab4_pricing_lab.png", "pricing", (360, 180, 1380, 1290)), [
          "Sliders for tier, lead time, weather, price and cost.",
          "The red line is the margin floor; the green line the chosen price."])
story("Chapter 11: leadership sees the outcome",
      crop("tab5_revenue.png", "revenue", (360, 240, 1380, 1380)), [
          "KPI cards and category mix.",
          "This view includes seeded synthetic history; filter to 'Live only' for real runs."])

story("Chapter 12: the whole flow by chat, offer first",
      crop("tab7_chat.png", "chat_offer", (370, 1035, 1370, 1975)), [
          ("Operator", "selects a guest and types /prearrival sunny."),
          ("Chat shows", "stages 1-5 with metrics, the SMS and the picture."),
          ("Then", "the flow pauses and waits for the guest.")])
story("Chapter 13: the guest replies in the same chat",
      crop("tab7_chat.png", "chat_reply", (370, 1990, 1370, 2525)), [
          ("Question", "is answered with no charge."),
          ("YES", "passes the consent gate and posts the folio charge."),
          ("Anything else", "that sounds like consent is asked to reply YES.")])

# ---------------------------------------------------------------- E: risks
divider("E. Risks, limits and next steps", "What must change before real guests")
page = slide("Risks and limits")
table(page, 0.6, 1.4, 12.1, [
    ["Risk", "What we saw", "Action"],
    ["False consent", "Injection text read as CONFIRM by 30B, 8B and Coder models",
     "Fixed: charge also needs a plain yes"],
    ["Synthetic data", "Propensity and revenue are not real", "Train and evaluate on booking history"],
    ["Drawn images", "Grounding tested on illustrations only", "Repeat with property photos"],
    ["Process crash", "Pricing server died once; cause unknown", "Auto-restart in place; watch stderr logs"],
    ["No authentication", "API open to local machine only", "Add auth and Twilio signature check"],
    ["No SMS gateway", "Messages are stored, not sent", "Integrate a provider with opt-in records"]],
      [2.4, 5.1, 4.6], 14, 0.55)

page = slide("Next steps")
for index, (head, body) in enumerate([
        ("1  Tune the consent gate", "6 of 12 test acceptances needed a second YES; widen the phrases using real replies."),
        ("2  Prove the model choice", "Real photos and 200+ labelled replies: Qwen3-VL-8B against 30B."),
        ("3  Use real data", "Retrain propensity on booking history; compare with logistic regression."),
        ("4  Pilot safely", "Authentication, SMS provider, opt-in handling and a human review queue.")]):
    y = 1.45 + index * 1.32
    box(page, 0.6, y, 3.6, 1.1, NAVY, head, 17, WHITE)
    box(page, 4.35, y, 8.35, 1.1, TINT, body, 16)

# ---------------------------------------------------------------- appendix
divider("Appendix", "Reference detail: API, checks, tests, method and how to run")
page = slide("Appendix 1: REST API", section="A1  REST API")
table(page, 0.6, 1.35, 12.1, [
    ["Method", "Path", "Purpose"],
    ["GET", "/api/v1/health", "SQLite, MCP, CUDA and model status"],
    ["GET", "/api/v1/reservations, /reservations/<id>", "list; detail with folio and trace"],
    ["POST", "/api/v1/triggers/pre-arrival", "run stages 1-5"],
    ["POST", "/api/v1/triggers/in-stay", "event-driven offer"],
    ["GET", "/api/v1/jobs/<offer_id>", "progress of an async trigger"],
    ["POST", "/api/v1/webhooks/guest-reply", "JSON or Twilio form; resumes the thread"],
    ["POST", "/api/v1/ml/simulate-pricing", "what-if pricing"],
    ["GET", "/api/v1/analytics/summary, /analytics/flows", "revenue KPIs; stage and flow metrics"],
    ["POST", "/api/v1/analytics/export", "write charts to outputs/"],
    ["GET", "/api/v1/assets/<name>", "property image"]], [1.2, 5.8, 5.1], 14, 0.42)

page = slide("Appendix 2: the ten guardrail checks", section="A2  Guardrail checks")
table(page, 0.6, 1.35, 12.1, [
    ["Check", "Passes when"], ["price_match", "every dollar amount in the SMS equals the locked price"],
    ["no_unverified_discount", "any percentage equals the computed discount"],
    ["pricing_token", "HMAC is valid, unexpired and bound to this offer"],
    ["margin_floor", "price ≥ marginal cost + $25"], ["max_discount", "discount ≤ 30%"],
    ["sms_length", "260 characters or fewer"], ["call_to_action", "the SMS asks for YES"],
    ["image_quality", "the model accepted the image"],
    ["frequency_cap", "no earlier offer in this phase"], ["sms_consent", "guest has not sent STOP"]],
      [3.4, 8.7], 14, 0.42)

page = slide("Appendix 3: reply messages each engine got wrong", section="A3  Reply test errors")
wrong = []
for k in LLM_ORDER:
    bad = [f"'{r['message']}' → {r['got'] or 'no answer'}" for r in llm[k]["reply"]["rows"]
           if r["got"] != r["expected"]]
    shown = 2 if k == "rules" else 3
    more = f"; and {len(bad) - shown} more" if len(bad) > shown else ""
    wrong.append([SHORT[k], len(bad), "; ".join(bad[:shown]) + more])
table(page, 0.6, 1.35, 12.1, [["Engine", "Errors", "Examples (message → answer)"], *wrong], [2.3, 0.8, 9.0], 12, 0.6)

page = slide("Appendix 4: benchmark method and how to reproduce", section="A4  Method and run commands")
text(page, 0.6, 1.4, 12.1, 3.2, [
    ("Hardware:", "RTX 3090 24 GB; models served one at a time by LM Studio, 8k context."),
    ("Reply set:", "34 messages: 12 CONFIRM, 10 DECLINE, 12 INQUIRY, labelled by the developer."),
    ("Pitch set:", "11 images, one call each; grounding is a keyword match on drawn objects."),
    ("Flows:", "six examples per vision engine on a fresh temporary database."),
    ("Propensity:", "40,000 synthetic rows; 70% train, 15% calibration, 15% test."),
    ("Not measured:", "vLLM or SGLang serving, concurrency, memory use at load, repeated trials.")], 16,
     bullets=True, space=10)
box(page, 0.6, 4.85, 12.1, 1.85, NAVY, [
    "python data/seed_generator.py      python api/app.py      streamlit run ui/app.py",
    "python presentation/benchmark_models.py ml  |  llm", "python scripts/capture_screens.py --run-flow",
    "python presentation/build_deck.py"], 15, WHITE)

# ---------------------------------------------------------------- glossary
DOMAIN = [
    ("Upsell", "Selling a guest a better room or an extra on top of the booking."),
    ("Ancillary revenue", "Income beyond the room rate: spa, dining, cabanas, late checkout."),
    ("Pre-arrival / In-stay", "Before check-in (here about 48 hours) / while the guest is at the resort."),
    ("ADR", "Average Daily Rate: room revenue divided by rooms sold."),
    ("ADR lift (as used here)", "Upgrade revenue divided by all room nights in the database."),
    ("RevPAR", "Revenue per available room; not computed by this system."),
    ("PMS", "Property Management System: reservations, rooms, housekeeping, folios."),
    ("POS", "Point of Sale: dining, spa and cabana bookings and charges."),
    ("Folio", "The guest's running bill for the stay."),
    ("Loyalty tier", "Member, Silver, Gold or Platinum; higher tiers include free perks."),
    ("Rate code", "How the room was booked; drives price and behaviour."),
    ("DIRECT_FLEX / ADV_PURCHASE", "Booked direct and flexible / prepaid early at a discount."),
    ("OTA / OTA_OPAQUE", "Online Travel Agency / a rate that hides the hotel until booked."),
    ("CORP", "Negotiated corporate rate."),
    ("Inventory buffer", "Rooms deliberately not upsold, kept for full-price walk-ins."),
    ("Walk-in", "A guest who books on arrival, usually at full rate."),
    ("Housekeeping status", "Dirty, clean or inspected: whether a room can be given out."),
    ("Rack price", "List price before any discount."),
    ("Marginal cost", "Extra cost of delivering one more sale."),
    ("Net margin / Margin floor", "Price minus cost / the lowest price allowed (cost + $25)."),
    ("Propensity", "Estimated probability that this guest accepts this offer."),
    ("Conversion rate", "Accepted offers divided by dispatched offers."),
]
ABBREVIATIONS = [
    ("AI / ML", "Artificial Intelligence / Machine Learning", "software that learns from data"),
    ("API / REST", "Application Programming Interface / HTTP style of API", "how parts talk to each other"),
    ("AUC / ROC", "Area Under the ROC Curve", "ranking quality; 0.5 is chance, 1.0 perfect"),
    ("Brier score", "mean squared error of probabilities", "lower means better calibrated"),
    ("CTA", "Call To Action", "the 'reply YES' request"),
    ("CUDA / GPU", "NVIDIA compute platform / Graphics Processing Unit", "hardware acceleration"),
    ("HMAC", "Hash-based Message Authentication Code", "signature that detects price tampering"),
    ("JSON", "JavaScript Object Notation", "structured text the model must return"),
    ("LLM / VLM", "Large Language Model / Vision-Language Model", "a VLM also reads images"),
    ("MCP", "Model Context Protocol", "standard way to expose tools to agents"),
    ("p95", "95th percentile", "95% of calls are at least this fast"),
    ("Q4 / Q8", "4-bit / 8-bit quantization", "smaller model weights, less memory"),
    ("SMS / MMS", "Short / Multimedia Message Service", "text / text with picture"),
    ("SQLite / WAL", "file database / Write-Ahead Logging", "storage safe for several processes"),
    ("TwiML", "Twilio Markup Language", "XML reply format for the SMS webhook"),
    ("UI", "User Interface", "the Streamlit screens"),
    ("VRAM", "Video RAM", "GPU memory that holds the model"),
    ("XGBoost", "Extreme Gradient Boosting", "decision-tree ensemble for propensity"),
    ("Calibration", "isotonic regression", "makes scores behave like probabilities"),
    ("LangGraph", "agent state-machine library", "runs the six stages"),
    ("Checkpoint / interrupt", "saved state / deliberate pause", "waits days for a reply"),
    ("Guardrail", "deterministic safety check", "can block what the model wrote"),
]
for part, start in enumerate((0, 11), start=1):
    page = slide(f"Glossary: hotel and revenue terms ({part} of 2)",
                 section="Glossary: domain terms" if part == 1 else None)
    table(page, 0.6, 1.35, 12.1, [["Term", "Meaning"], *DOMAIN[start:start + 11]], [3.2, 8.9], 14, 0.44)
for part, start in enumerate((0, 11), start=1):
    page = slide(f"Abbreviations and technical terms ({part} of 2)",
                 section="Abbreviations and technical terms" if part == 1 else None)
    table(page, 0.6, 1.35, 12.1, [["Short form", "Stands for", "In plain words"], *ABBREVIATIONS[start:start + 11]],
          [2.5, 5.0, 4.6], 13, 0.44)

# ---------------------------------------------------------------- table of contents
half = (len(toc) + 1) // 2
for column, entries in enumerate((toc[:half], toc[half:])):
    table(contents, 0.6 + column * 6.15, 1.45, 5.95, [["Section", "Slide"], *[[n, s] for n, s in entries]],
          [5.0, 0.95], 15, 0.5)

prs.save(OUT)
print(f"{OUT}  ({len(prs.slides)} slides)")
