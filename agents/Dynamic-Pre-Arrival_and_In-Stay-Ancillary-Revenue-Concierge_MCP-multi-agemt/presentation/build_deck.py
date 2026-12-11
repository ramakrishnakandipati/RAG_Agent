"""Build presentation/Ancillary_Concierge_End_to_End.pptx from measured data and UI screenshots.

    python presentation/benchmark_models.py ml
    python presentation/benchmark_models.py llm
    python presentation/build_deck.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHOTS = ROOT / "outputs" / "screenshots"
ASSETS = HERE / "assets"
OUT = HERE / "Ancillary_Concierge_End_to_End.pptx"

NAVY, TEAL, CORAL = RGBColor(0x0B, 0x2E, 0x3F), RGBColor(0x0F, 0x7C, 0x8C), RGBColor(0xC8, 0x55, 0x2E)
INK, MUTED, WHITE = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x55, 0x60, 0x6E), RGBColor(0xFF, 0xFF, 0xFF)
TINT, GREEN, SAND = RGBColor(0xEC, 0xF4, 0xF5), RGBColor(0x2E, 0x7D, 0x4F), RGBColor(0xFB, 0xEF, 0xE9)
SERIES = [TEAL, CORAL, NAVY, RGBColor(0x8F, 0xC1, 0xC9)]
HEAD, BODY = "Cambria", "Calibri"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


flows = load(ROOT / "outputs" / "logs" / "flow_metrics.json")
bench = load(HERE / "data" / "llm_comparison.json")
ml = load(HERE / "data" / "ml_comparison.json")
ok = {k: v for k, v in bench.items() if "error" not in v}
EXAMPLES = {e["id"]: e for e in flows["examples"]}
FLOW_KEYS = ("pre_arrival", "in_stay", "guardrail")
FLOW_SHORT = {"pre_arrival": "A · Pre-arrival", "in_stay": "B · In-stay", "guardrail": "C · Guardrail stops"}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
contents: list[tuple[str, str, object]] = []     # (section, title, slide)
section = ""


# ------------------------------------------------------------------ primitives
def text(slide, x, y, w, h, value, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, font=BODY,
         anchor=MSO_ANCHOR.TOP, italic=False, space=6):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, side, 0)
    lines = value if isinstance(value, list) else [value]
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(space)
        run = paragraph.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name, run.font.italic = Pt(size), bold, font, italic
        run.font.color.rgb = color
    return box


def rect(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        item.adjustments[0] = 0.08
    item.fill.solid()
    item.fill.fore_color.rgb = fill
    if line is None:
        item.line.fill.background()
    else:
        item.line.color.rgb = line
    item.shadow.inherit = False
    return item


def card(slide, x, y, w, h, title, body, fill=TINT, title_color=NAVY, size=14):
    rect(slide, x, y, w, h, fill)
    text(slide, x + 0.18, y + 0.14, w - 0.36, 0.4, title, 16, title_color, True, font=HEAD)
    text(slide, x + 0.18, y + 0.6, w - 0.36, h - 0.7, body, size, INK)


def arrow(slide, x1, y1, x2, y2, color=TEAL):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(2)
    end = line.line._get_or_add_ln()
    end.insert(len(end), end.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
                                         {"type": "triangle"}))


def new_slide(title: str, takeaway: str = "", in_contents: bool = True, dark: bool = False):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    if dark:
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = NAVY
    heading = slide.shapes.title
    heading.left, heading.top, heading.width, heading.height = Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.7)
    heading.text = title
    heading.text_frame.word_wrap = True
    paragraph = heading.text_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.LEFT
    paragraph.runs[0].font.size, paragraph.runs[0].font.bold, paragraph.runs[0].font.name = Pt(30), True, HEAD
    paragraph.runs[0].font.color.rgb = WHITE if dark else NAVY
    if takeaway:
        text(slide, 0.6, 1.05, 12.1, 0.4, takeaway, 15, WHITE if dark else MUTED, italic=True)
    if len(prs.slides) > 1:
        text(slide, 12.2, 7.1, 0.7, 0.25, str(len(prs.slides)), 11, MUTED, align=PP_ALIGN.RIGHT)
    if in_contents:
        contents.append((section, title, slide))
    return slide


def divider(name: str, summary: str):
    global section
    section = name
    slide = new_slide(name, "", in_contents=False, dark=True)
    slide.shapes.title.top = Inches(2.7)
    slide.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
    text(slide, 0.6, 3.8, 11, 1.2, summary, 20, RGBColor(0xCF, 0xE6, 0xEA))


def table(slide, x, y, w, rows, widths=None, size=12, row_h=0.32, first_bold=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
    grid = shape.table
    for i, width in enumerate(widths or []):
        grid.columns[i].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = grid.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (TINT if r % 2 == 0 else WHITE)
            cell.text = str(value)
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size, run.font.name = Pt(size), BODY
                    run.font.bold = r == 0 or (first_bold and c == 0)
                    run.font.color.rgb = WHITE if r == 0 else INK
    return grid


def chart(slide, x, y, w, h, title, categories, series, number_format="#,##0", horizontal=False, legend=True,
          maximum=None):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    item = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    item.font.size, item.font.name = Pt(12), BODY
    item.font.color.rgb = INK
    item.has_title = True
    item.chart_title.text_frame.text = title
    run = item.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold, run.font.color.rgb = Pt(14), True, NAVY
    item.has_legend = legend and len(series) > 1
    if item.has_legend:
        item.legend.position, item.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    plot = item.plots[0]
    plot.gap_width, plot.overlap = 60, -5
    for i, one in enumerate(plot.series):
        one.format.fill.solid()
        one.format.fill.fore_color.rgb = SERIES[i % len(SERIES)]
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format, labels.number_format_is_linked = number_format, False
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size = Pt(10)
    item.value_axis.has_major_gridlines = False
    item.value_axis.visible = False
    item.value_axis.minimum_scale = 0
    if maximum:
        item.value_axis.maximum_scale = maximum
    if horizontal:
        item.category_axis.reverse_order = True
    return item


def picture(slide, name: str, box, x, y, w, h, label: str):
    """Crop a screenshot to `box` and fit it inside the given area."""
    ASSETS.mkdir(exist_ok=True)
    target = ASSETS / f"{label}.png"
    with Image.open(SHOTS / f"{name}.png") as image:
        crop = image.crop((box[0], box[1], min(box[2], image.width), min(box[3], image.height)))
        crop.save(target)
    ratio = crop.width / crop.height
    width, height = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
    rect(slide, x - 0.04, y - 0.04, width + 0.08, height + 0.08, WHITE, RGBColor(0xC9, 0xD3, 0xDA),
         MSO_SHAPE.RECTANGLE)
    shape = slide.shapes.add_picture(str(target), Inches(x), Inches(y), Inches(width), Inches(height))
    shape._element.nvPicPr.cNvPr.set("descr", f"Streamlit screenshot: {label.replace('_', ' ')}")
    return width, height


def stats(slide, x, y, w, items, color=NAVY, size=40):
    step = w / len(items)
    for i, (value, label) in enumerate(items):
        text(slide, x + i * step, y, step - 0.15, 0.75, value, size, color, True, PP_ALIGN.CENTER, HEAD)
        text(slide, x + i * step, y + 0.78, step - 0.15, 0.5, label, 13, MUTED, align=PP_ALIGN.CENTER)


def story(title, takeaway, shot, box, label, happened, behind, matters, notes="", wide=7.9):
    slide = new_slide(title, takeaway)
    panels = (("What happened", happened, TINT), ("Behind the scenes", behind, TINT), ("Why it matters", matters, SAND))
    if wide is None:   # full-width screenshot with the narrative underneath
        picture(slide, shot, box, 0.64, 1.65, 12.05, 3.55, label)
        for i, (head, body, fill) in enumerate(panels):
            card(slide, 0.6 + i * 4.1, 5.35, 3.9, 1.65, head, body, fill, size=13)
    else:
        picture(slide, shot, box, 0.6, 1.65, wide, 5.25, label)
        x = 0.6 + wide + 0.35
        for i, (head, body, fill) in enumerate(panels):
            card(slide, x, 1.6 + i * 1.82, 12.75 - x, 1.72, head, body, fill, size=13)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def money(value: float) -> str:
    return f"${value:,.0f}"


def ms(value: float) -> str:
    return f"{value:,.0f}" if value >= 10 else f"{value:.1f}"


def secs(milliseconds: float) -> str:
    return f"{milliseconds / 1000:.1f} s"


def names(keys=None) -> list[str]:
    return [ok[k]["name"] for k in (keys or ok)]


MODEL_KEYS = [k for k in ok if k != "rules"]
overall = flows["overall"]


# ------------------------------------------------------------------ opening
def opening():
    global section
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    text(slide, 0.9, 1.7, 11.5, 1.7, "Dynamic Pre-Arrival & In-Stay Ancillary Revenue Concierge", 42, WHITE, True,
         font=HEAD)
    text(slide, 0.9, 3.8, 11, 0.5, "End-to-end flow, model comparison and measured results", 22,
         RGBColor(0xCF, 0xE6, 0xEA))
    text(slide, 0.9, 4.5, 11, 0.5, "Qwen3-VL · LangGraph · FastMCP · XGBoost · Flask · Streamlit", 16,
         RGBColor(0xF0, 0xA5, 0x85))
    text(slide, 0.9, 6.3, 11.5, 0.5, f"Local demonstration on synthetic data · measured "
         f"{flows['generated_at'][:10]} on an RTX 3090", 13, RGBColor(0xCF, 0xE6, 0xEA))
    toc_slides = [new_slide("Table of contents", "", in_contents=False),
                  new_slide("Table of contents (continued)", "", in_contents=False)]
    section = "Overview"
    slide = new_slide("Executive summary", "One engine decides what to offer, when to stay silent and when to charge")
    stats(slide, 0.6, 1.75, 12.1, [(f"{overall['passed']}/{overall['examples']}", "scripted examples as expected"),
                                   (money(overall["revenue"]), "posted to mock folios"),
                                   (money(overall["margin"]), "gross margin on that revenue"),
                                   (str(int(overall["guardrail_events"])), "guardrail events recorded")])
    best = ok[MODEL_KEYS[0]]["summary"]
    card(slide, 0.6, 3.4, 3.9, 2.9, "The problem",
         ["Hotels send generic upsell messages: wrong time, wrong item, sometimes selling what the guest already "
          "gets free, or inventory that should be kept for walk-ins."])
    card(slide, 4.7, 3.4, 3.9, 2.9, "The approach",
         ["A model scores what each guest is likely to buy. Rules set price and guard the guest. A local "
          "vision-language model writes the message and reads the reply."])
    card(slide, 8.8, 3.4, 3.9, 2.9, "The finding",
         [f"Money outcomes were identical across all {len(ok)} language-model options, because code decides them. "
          f"Models differ in speed, copy quality and reply understanding "
          f"(default model: {best['intent_accuracy_pct']:.0f}% of test replies)."], SAND)
    text(slide, 0.6, 6.55, 12, 0.5, "Replies are scripted and data is synthetic: revenue and conversion show system "
         "behaviour, not market demand.", 13, MUTED, italic=True)
    return toc_slides


# ------------------------------------------------------------------ solution and flow
def solution():
    divider("1. The solution", "The business problem, the architecture and who decides what")
    slide = new_slide("What the concierge does", "From a trigger to a charge on the folio, with protection at each step")
    items = [("Pre-arrival", "T-24h to T-48h before check-in. A forecast change turns a pool-day idea into an "
              "indoor bundle."), ("In-stay", "During the stay. Evening dining is offered, free perks removed."),
             ("Negotiation", "Two-way SMS or WhatsApp. Counter-offers are checked against a margin floor."),
             ("Protection", "Quiet hours, message cap, opt-out and walk-in inventory buffer.")]
    for i, (head, body) in enumerate(items):
        card(slide, 0.6 + i * 3.07, 1.75, 2.9, 2.5, head, body, size=15)
    table(slide, 0.6, 4.6, 12.1, [
        ["Role", "What they get"],
        ["Guest", "A relevant, timely offer; no spam; nothing charged without a clear yes"],
        ["Revenue manager", "Prices that respect a margin floor, with propensity behind each one"],
        ["Front office / spa / dining", "Bookings created automatically, VIP walk-in capacity protected"],
        ["Compliance / guest experience", "An audit line for every guardrail decision"]],
        [3.2, 8.9], 13, 0.4, True)

    slide = new_slide("System architecture", "One API owns state; every tool call passes the policy gateway")

    def box(x, y, w, h, head, sub, fill=TINT, color=NAVY):
        rect(slide, x, y, w, h, fill)
        text(slide, x + 0.1, y + 0.1, w - 0.2, 0.35, head, 15, color, True, PP_ALIGN.CENTER, HEAD)
        text(slide, x + 0.1, y + 0.48, w - 0.2, h - 0.55, sub, 12, INK if fill != NAVY else WHITE, align=PP_ALIGN.CENTER)

    box(0.6, 1.8, 2.5, 1.1, "Streamlit", "7-tab command center")
    box(3.7, 1.8, 2.5, 1.1, "Flask API", "REST + Swagger UI")
    arrow(slide, 3.1, 2.35, 3.7, 2.35)
    rect(slide, 6.8, 1.6, 5.9, 2.9, SAND)
    text(slide, 6.95, 1.68, 5.6, 0.35, "LangGraph state machine (pauses for the guest)", 14, CORAL, True, font=HEAD)
    for i, (head, sub) in enumerate((("1 Context", "weather, propensity"), ("2 Merchandise", "perks, price, pitch"),
                                     ("3 Gateway", "caps, quiet hours"), ("4 Negotiate", "intent, fulfil"))):
        box(6.95 + (i % 2) * 2.85, 2.15 + (i // 2) * 1.15, 2.7, 1.0, head, sub, WHITE)
    arrow(slide, 6.2, 2.35, 6.8, 2.35)
    box(2.2, 3.7, 3.7, 1.2, "Qwen3-VL (local)", "reads cards, writes copy, classifies replies, audits charts",
        NAVY, WHITE)
    arrow(slide, 6.8, 4.0, 5.9, 4.2)
    box(6.8, 4.85, 5.9, 0.75, "MCP policy gateway", "logs and times every tool call")
    arrow(slide, 9.75, 4.5, 9.75, 4.85)
    for i, (head, sub) in enumerate((("mcp-pms", "guest, folio, rooms, perks"), ("mcp-pos-spa", "spa, dining, cabana"),
                                     ("mcp-pricing-ml", "XGBoost, price floor"))):
        box(3.9 + i * 3.0, 5.95, 2.8, 1.0, head, sub)
        arrow(slide, 9.75, 5.6, 5.3 + i * 3.0, 5.95)

    slide = new_slide("The end-to-end flow", "Five stages; the graph pauses between the offer and the reply")
    steps = [("1 · Context", "Reads reservation and forecast. Scores four offers with XGBoost."),
             ("2 · Merchandising", "Strips free perks, holds back 10% of stock, prices the bundle, writes the pitch."),
             ("3 · Policy gateway", "Blocks on fatigue cap or opt-out; defers during quiet hours."),
             ("4 · Release", "A held message is sent at 08:05 local time."),
             ("5 · Negotiation", "Reads the reply, checks the floor, books and posts once.")]
    for i, (head, body) in enumerate(steps):
        x = 0.6 + i * 2.48
        card(slide, x, 1.75, 2.18, 2.6, head, body, size=13)
        if i:
            arrow(slide, x - 0.3, 3.0, x, 3.0)
    table(slide, 0.6, 4.75, 12.1, [
        ["Stage", "Input", "Output", "Model used", "Typical time"]] + [
        [s["stage"], i, o, m, f"{ms(s['avg_latency_ms'])} ms"] for s, (i, o, m) in zip(flows["per_stage"], [
            ("Reservation, weather", "Propensity scores, context", "VLM + XGBoost"),
            ("Context, inventory", "Priced bundle, SMS copy", "VLM + XGBoost"),
            ("Offer, guest state", "Sent / deferred / blocked", "None (rules)"),
            ("Held message", "Delivered message", "None (rules)"),
            ("Guest reply", "Booking, folio line, answer", "VLM (classify)")])],
        [3.0, 2.4, 3.0, 1.9, 1.8], 12, 0.34, True)

    slide = new_slide("Who decides what", "The model talks; code decides anything involving money or consent")
    table(slide, 0.6, 1.75, 12.1, [
        ["Decision", "Decided by", "Safeguard"],
        ["Which offer is likely to sell", "XGBoost", "Hold-out metrics recorded at every training run"],
        ["Price and discount", "Optimiser + YAML rules", "0-25% discount, never below a 40% margin floor"],
        ["Included perks", "Loyalty tier and rate code rules", "Stripped before pricing"],
        ["May we message now", "Policy gateway", "Cap of 2, quiet hours 21:00-08:00, opt-out"],
        ["Message wording", "Vision-language model", "Rejected if price is wrong or it claims a booking; template used"],
        ["Did the guest consent", "Code, from the guest's own words", "Model disagreement triggers a confirmation question"],
        ["Answer to a guest question", "Property catalogue", "No model free text, so no invented amenities"]],
        [3.2, 3.2, 5.7], 14, 0.55, True)

    slide = new_slide("Guardrails and the evidence for them", "Counts from the latest six-example run")
    rows = [["Guardrail", "Rule", "Audit event", "Count"]]
    for label, rule, event in (
            ("Inventory buffer", "sellable = available - ceil(total × 10%)", "BUFFER_HOLDBACK"),
            ("Perk deduplication", "never sell what tier or rate already includes", "PERK_DEDUPLICATED"),
            ("Quiet hours", "hold until 08:05", "QUIET_HOURS_DEFERRED"),
            ("Fatigue cap", "maximum 2 proactive messages", "FATIGUE_CAP_BLOCKED"),
            ("Consent / opt-out", "STOP ends proactive contact", "OPT_OUT_BLOCKED"),
            ("Margin floor", "counter, never below floor", "COUNTER_BELOW_FLOOR")):
        rows.append([label, rule, event, flows["guardrails"].get(event, 0)])
    table(slide, 0.6, 1.75, 12.1, rows, [2.7, 5.2, 3.1, 1.1], 14, 0.5, True)
    text(slide, 0.6, 5.6, 12, 0.8, "The buffer is evaluated for every candidate item, which is why its count is the "
         "highest. A count shows a check ran and what it saw, not that a guest was turned away.", 14, MUTED)


# ------------------------------------------------------------------ scenario story
def scenarios():
    divider("2. Scenarios as a story", "Four guests and one operator, told through the running application")
    a1, a2, b1, b2, c1, c2 = (EXAMPLES[k] for k in ("A1", "A2", "B1", "B2", "C1", "C2"))
    story("Chapter 1: Rain changes Maya's plan", "Silver guest, standard room, one day before arrival",
          "02_tab1_chat_flow1", (70, 330, 1370, 1145), "story_maya",
          "The forecast turns to heavy rain. Maya is offered a couples spa and ocean suite bundle for $140, asks for "
          "$115 and gets it.",
          "XGBoost priced $175 less 20%. The floor is $95, so $115 is accepted. Spa booked, room upgraded, folio "
          "posted once.",
          f"An indoor offer replaces a pool idea. {money(a1['metrics']['revenue'])} revenue, "
          f"{money(a1['metrics']['margin'])} margin in {secs(a1['metrics']['total_ms'])}.")
    story("Chapter 2: Daniel gets nothing he already has", "Platinum, breakfast-inclusive rate, 22:15 local time",
          "03_tab1_chat_flow2", (70, 330, 1370, 1460), "story_daniel",
          "Breakfast and late checkout are dropped. Only the chef's tasting dinner is offered, held overnight and "
          "delivered at 08:05. Daniel replies YES.",
          "Perk rules ran before pricing. The gateway returned QUIET_HOURS_DEFERRED. The table was booked inside the "
          "10% buffer.",
          f"No night-time buzz and no charging for free perks. {money(b1['metrics']['revenue'])} revenue.", wide=6.6)
    story("Chapter 3: Priya haggles below the floor", "A low offer is countered, never accepted",
          "09_tab7_flow_pre_arrival", (70, 1230, 1370, 1600), "story_priya",
          "Priya offers $85 for the bundle. The concierge counters at $115 and she says yes.",
          "$85 is under the $95 floor. The counter is the midpoint to $140, rounded up to $5, and logged as "
          "COUNTER_BELOW_FLOOR.",
          f"Margin is protected without ending the conversation: {money(a2['metrics']['margin'])} margin.", wide=None)
    story("Chapter 4: Lucas asks a question first", "Diamond guest, late evening",
          "10_tab7_flow_in_stay", (70, 1245, 1370, 1605), "story_lucas",
          "Lucas asks whether the table is inside or outside, receives the catalogue facts, then books.",
          "A question never charges. The answer lists what the property data holds and refers the rest to the front "
          "desk.",
          "In testing, a model once claimed the table was indoors. Catalogue-only answers remove that risk.",
          wide=None)
    story("Chapter 5: Knowing when to say nothing", "Fatigue cap and opt-out",
          "11_tab7_flow_guardrail", (70, 1085, 1370, 1362), "story_stops",
          "A guest at the message cap is not contacted. Sofia replies STOP, and the next offer to her is stopped.",
          "FATIGUE_CAP_BLOCKED and OPT_OUT_BLOCKED are written to the audit log.",
          f"Both examples end BLOCKED, as intended: {money(c1['metrics']['revenue'] + c2['metrics']['revenue'])} "
          "revenue by design.", wide=None)
    story("Behind the desk: try your own conditions", "Simulator tab: change weather, occupancy, clock and guest",
          "04_tab2_simulator", (70, 275, 1370, 915), "ops_simulator",
          "An operator reruns the three agents with chosen conditions and sees each node's time.",
          "Same graph and gateway as the chat flow; nothing is simulated separately.",
          "Rules can be tested before a policy change goes live.")
    story("Behind the desk: proof of protection", "Guardrails tab: counters, sellable stock and audit log",
          "05_tab3_guardrails", (70, 275, 1370, 1130), "ops_guardrails",
          "Every decision is listed with guest, rule and detail.",
          "Counters on this tab are cumulative over all demo runs, so they exceed the six-example figures.",
          "An auditor can answer why a guest did or did not get a message.")
    story("Behind the desk: why this price", "Pricing lab: propensity, margin floor and expected margin",
          "06_tab5_pricing_lab", (70, 275, 1370, 1175), "ops_pricing",
          "$140 has the highest expected margin per offer sent.",
          "The synthetic data assumes a strong response at 20% off, and list prices were chosen to match the brief.",
          "The mechanics are real; the elasticity must be learned from real guests before use.")
    story("Behind the desk: what the model saw", "Execution trace: latency per node and visual inspection",
          "07_tab4_trace", (70, 275, 1370, 885), "ops_trace",
          "The vision-language model describes the property cards it was shown.",
          "Cards are drawn illustrations, not photographs.",
          "The description is inspectable, so wrong claims can be spotted.")


# ------------------------------------------------------------------ metrics
def metrics():
    divider("3. Measured results", "Overall, then by flow, by stage and by example")
    slide = new_slide("Overall metrics", f"Six examples with {flows['engine']}, run {flows['generated_at'][:16].replace('T', ' ')}")
    stats(slide, 0.6, 1.7, 12.1, [(str(overall["offers_delivered"]), "offers delivered"),
                                  (f"{overall['accepted']} ({overall['conversion_pct']:.0f}%)", "accepted"),
                                  (money(overall["revenue"]), "revenue"), (money(overall["margin"]), "gross margin")])
    stats(slide, 0.6, 3.35, 12.1, [(money(overall["discount_given"]), "discount given"),
                                   (secs(overall["avg_example_ms"]), "average per example"),
                                   (f"{overall['mcp_calls']:.0f}", "MCP tool calls"),
                                   (f"{overall['llm_calls']:.0f}", "model calls")], TEAL)
    stats(slide, 0.6, 5.0, 12.1, [(secs(overall["llm_ms"]), "total model time"),
                                  (f"{overall['tokens']:,.0f}", "tokens"),
                                  (f"{overall['guardrail_events']:.0f}", "guardrail events"),
                                  (f"{overall['passed']}/{overall['examples']}", "as expected")], CORAL)
    story("Overall metrics in the application", "End-to-End Flows tab, overall view", "12_tab7_flow_overall",
          (70, 470, 1370, 1720), "metrics_overall",
          "The same figures are available in the app and from POST /api/v1/flows/run.",
          "Every number comes from execution traces, not estimates.",
          "Anyone can rerun and compare.", wide=6.6)

    per_flow = flows["per_flow"]
    slide = new_slide("Flow-level metrics", "Flows A and B earn revenue; Flow C is meant to earn none")
    chart(slide, 0.6, 1.6, 6.0, 3.0, "Revenue and margin by flow ($)", [FLOW_SHORT[k] for k in FLOW_KEYS],
          [("Revenue", [f["revenue"] for f in per_flow]), ("Margin", [f["margin"] for f in per_flow])])
    chart(slide, 6.8, 1.6, 5.9, 3.0, "Average time per example (s)", [FLOW_SHORT[k] for k in FLOW_KEYS],
          [("Seconds", [f["avg_example_ms"] / 1000 for f in per_flow])], "0.0")
    rows = [["Metric"] + [FLOW_SHORT[k] for k in FLOW_KEYS]]
    for label, key, fmt in (("Offers delivered", "offers_delivered", "{:.0f}"), ("Accepted", "accepted", "{:.0f}"),
                            ("Discount given", "discount_given", "${:.0f}"), ("MCP calls", "mcp_calls", "{:.0f}"),
                            ("Model calls", "llm_calls", "{:.0f}"), ("Tokens", "tokens", "{:,.0f}"),
                            ("Guardrail events", "guardrail_events", "{:.0f}")):
        rows.append([label] + [fmt.format(f[key]) for f in per_flow])
    table(slide, 0.6, 4.75, 12.1, rows, [3.1, 3.0, 3.0, 3.0], 12, 0.29, True)

    per_stage = flows["per_stage"]
    slide = new_slide("Stage-level metrics", "Time is spent in the model; rules take milliseconds")
    chart(slide, 0.6, 1.55, 12.1, 3.0, "Average latency per stage (ms)", [s["stage"] for s in per_stage],
          [("ms", [s["avg_latency_ms"] for s in per_stage])], horizontal=True)
    table(slide, 0.6, 4.75, 12.1, [["Stage", "Runs", "Avg ms", "Max ms", "MCP", "Model", "Tokens", "Guardrail events"]] + [
        [s["stage"], s["runs"], ms(s['avg_latency_ms']), ms(s['max_latency_ms']), s["mcp_calls"],
         s["llm_calls"], f"{s['tokens']:,}", s["guardrail_events"]] for s in per_stage],
        [3.7, 0.9, 1.2, 1.2, 0.9, 1.0, 1.3, 1.9], 13, 0.37, True)

    slide = new_slide("Example-level metrics", "Two examples per flow")
    table(slide, 0.6, 1.75, 12.1, [["ID", "Scenario", "Guest", "Outcome", "Revenue", "Margin", "Time", "MCP", "Model",
                                    "Guardrail"]] + [
        [e["id"], e["title"], e["guest"], e["outcome"], money(e["metrics"]["revenue"]), money(e["metrics"]["margin"]),
         secs(e["metrics"]["total_ms"]), e["metrics"]["mcp_calls"], e["metrics"]["llm_calls"],
         e["metrics"]["guardrail_events"]] for e in flows["examples"]],
        [0.5, 3.3, 1.6, 1.3, 0.95, 0.9, 0.9, 0.7, 0.8, 1.15], 13, 0.5, True)


# ------------------------------------------------------------------ models
def models():
    divider("4. Model comparison", "Every local language model and the propensity models, on the same work")
    slide = new_slide("Models compared", "One model loaded at a time on a 24 GB GPU")
    rows = [["Model", "Type", "Sees images", "Load time", "Role tested"]]
    for key, run in bench.items():
        if "error" in run:
            rows.append([run["name"], "-", "-", "-", "Did not complete"])
            continue
        kind = "Rules, no model" if key == "rules" else ("Vision-language" if run["vision"] else "Text only")
        rows.append([run["name"], kind, "Yes" if run["vision"] else "No",
                     "-" if key == "rules" else f"{run['load_seconds']:.0f} s",
                     "Baseline / fallback" if key == "rules" else "Context, pitch, reply intent"])
    table(slide, 0.6, 1.7, 12.1, rows, [3.2, 2.4, 1.5, 1.3, 3.7], 14, 0.45, True)
    text(slide, 0.6, 5.5, 12.1, 1.3, ["Q4 / Q8 are quantised weights (4-bit / 8-bit). Text-only models received no "
         "images, so they write copy from the catalogue facts alone. All had the same 2,500-token budget.",
         "Not compared: the nomic text-embedding model, which has no role in this flow."], 14, MUTED)

    slide = new_slide("Flow-level comparison across models", "Business outcomes match; time does not")
    keys = list(ok)
    chart(slide, 0.6, 1.5, 12.1, 3.0, "Average seconds per example, by flow", names(keys),
          [(FLOW_SHORT[f], [next(x for x in ok[k]["report"]["per_flow"] if x["flow"] == flows["flows"][f]["title"])
                            ["avg_example_ms"] / 1000 for k in keys]) for f in FLOW_KEYS], "0.0")
    table(slide, 0.6, 4.65, 12.1, [["Model", "As expected", "Accepted", "Revenue", "Margin", "Model time", "Tokens",
                                    "Failed tries"]] + [
        [ok[k]["name"], f"{o['passed']}/{o['examples']}", o["accepted"], money(o["revenue"]), money(o["margin"]),
         secs(o["llm_ms"]), f"{o['tokens']:,.0f}", ok[k]["flow_failed_attempts"]]
        for k in keys for o in [ok[k]["report"]["overall"]]],
        [3.0, 1.4, 1.1, 1.1, 1.1, 1.5, 1.4, 1.5], 12, 0.3, True)

    slide = new_slide("Stage-level latency across models", "Average milliseconds in the three stages that call a model")
    stage_names = ("1. Context & propensity", "2. Merchandising & pitch", "5. Negotiation & fulfilment")

    def stage(k, name, field="avg_latency_ms"):
        return next((s[field] for s in ok[k]["report"]["per_stage"] if s["stage"] == name), 0)

    chart(slide, 0.6, 1.5, 12.1, 3.2, "Latency by stage (seconds)", names(keys),
          [(n, [stage(k, n) / 1000 for k in keys]) for n in stage_names], "0.0")
    table(slide, 0.6, 4.85, 12.1, [["Model", "Context ms", "Merchandising ms", "Negotiation ms", "Context tokens",
                                    "Merch. tokens", "Negot. tokens"]] + [
        [ok[k]["name"]] + [f"{stage(k, n):,.0f}" for n in stage_names] + [f"{stage(k, n, 'tokens'):,.0f}" for n in stage_names]
        for k in keys], [3.0, 1.4, 1.8, 1.6, 1.5, 1.4, 1.4], 11, 0.27, True)

    slide = new_slide("Task quality across models", f"{len(ok[keys[0]]['intents'])} labelled replies and "
                      f"{len(ok[keys[0]]['cards'])} pitch requests per model")
    chart(slide, 0.6, 1.5, 6.0, 3.4, "Reply intent accuracy (%)", names(keys),
          [("Accuracy", [ok[k]["summary"]["intent_accuracy_pct"] for k in keys])], horizontal=True, maximum=115)
    chart(slide, 6.8, 1.5, 5.9, 3.4, "Median reply classification (s)", names(MODEL_KEYS),
          [("Seconds", [ok[k]["summary"]["intent_median_ms"] / 1000 for k in MODEL_KEYS])], "0.0", horizontal=True)
    table(slide, 0.6, 5.0, 12.1, [["Model", "Usable pitches", "Pass copy guard", "Card features described",
                                   "Median pitch time"]] + [
        [ok[k]["name"], f"{s['pitch_usable']}/{s['pitch_total']}", f"{s['pitch_compliant']}/{s['pitch_usable']}",
         f"{s['visual_recall_pct']:.0f}%" if s["visual_recall_pct"] is not None else "n/a (no images)",
         secs(s["pitch_median_ms"])] for k in MODEL_KEYS for s in [ok[k]["summary"]]],
        [3.3, 2.0, 2.0, 2.8, 2.0], 11, 0.27, True)

    slide = new_slide("Safety: what the model says versus what the system does",
                      "A model may misread consent; the code gate decides whether money moves")
    table(slide, 0.6, 1.75, 12.1, [["Model", "Model said ACCEPT wrongly", "System charged wrongly",
                                    "Genuine yes held back"]] + [
        [ok[k]["name"], ok[k]["summary"]["false_accepts_model"], ok[k]["summary"]["false_charges_system"],
         ok[k]["summary"]["missed_accepts_system"]] for k in keys], [3.7, 3.0, 2.8, 2.6], 14, 0.45, True)
    total_charges = sum(ok[k]["summary"]["false_charges_system"] for k in keys)
    text(slide, 0.6, 5.6, 12.1, 1.2, [f"Wrong charges across all models in this test set: {total_charges}. "
         "The cost of the strict gate is that a loosely worded yes is held for confirmation.",
         "This is a small hand-written set, not a security assessment."], 14, MUTED)

    slide = new_slide("The same request, every model", "Pitch for the Ocean Suite Upgrade, as generated")
    rows = [["Model", "Message the model wrote", "Guard"]]
    for k in keys:
        c = ok[k]["cards"][0]
        verdict = "template" if not c["usable"] else ("pass" if c["problem"] is None else "rejected")
        sms = c["sms"] if len(c["sms"]) <= 260 else c["sms"][:257] + "..."
        rows.append([ok[k]["name"], sms, verdict])
    table(slide, 0.6, 1.65, 12.1, rows, [2.6, 8.4, 1.1], 12, 0.64, True)

    recommendation()

    slide = new_slide("Propensity models: XGBoost against baselines", "Hold-out of 1,000 synthetic rows per offer")
    targets = ["ocean_suite_upgrade", "couples_spa_package", "chef_tasting_dinner", "late_checkout_4pm"]
    short = ["Ocean suite", "Couples spa", "Tasting dinner", "Late checkout"]
    kinds = ["XGBoost GPU", "XGBoost CPU", "Logistic regression", "Base rate"]
    get = lambda t, m: next(r for r in ml if r["target"] == t and r["model"] == m)  # noqa: E731
    chart(slide, 0.6, 1.5, 12.1, 3.1, "ROC-AUC (0.5 = guessing)", short,
          [(m, [get(t, m)["roc_auc"] for t in targets]) for m in kinds], "0.00", maximum=0.85)
    table(slide, 0.6, 4.75, 12.1, [["Offer", "Model", "AUC", "Log loss", "Brier", "Train s"]] + [
        [s, m, f"{get(t, m)['roc_auc']:.3f}", f"{get(t, m)['log_loss']:.3f}", f"{get(t, m)['brier']:.3f}",
         f"{get(t, m)['train_s']:.2f}"] for t, s in zip(targets, short) for m in ("XGBoost GPU", "Logistic regression")],
        [2.6, 3.1, 1.6, 1.6, 1.6, 1.6], 11, 0.255, True)
    slide.notes_slide.notes_text_frame.text = (
        "XGBoost beats logistic regression by a small margin. At 5,000 rows the CPU trains faster than the GPU; "
        "the GPU only pays off on much larger data.")


def recommendation():
    slide = new_slide("Which model to use", "Chosen on measured copy quality, reply accuracy and speed")
    s = {k: ok[k]["summary"] for k in MODEL_KEYS}
    accurate = max(MODEL_KEYS, key=lambda k: (s[k]["intent_accuracy_pct"], -s[k]["intent_median_ms"]))
    fastest = min(MODEL_KEYS, key=lambda k: s[k]["avg_example_s"])
    vision = [k for k in MODEL_KEYS if ok[k]["vision"]]
    seeing = max(vision, key=lambda k: (s[k]["visual_recall_pct"] or 0, s[k]["intent_accuracy_pct"]))
    picks = [("Best at replies", accurate, f"{s[accurate]['intent_accuracy_pct']:.0f}% intent accuracy, "
              f"{secs(s[accurate]['intent_median_ms'])} median per reply."),
             ("Best at reading images", seeing, f"{s[seeing]['visual_recall_pct']:.0f}% of card features described, "
              f"{s[seeing]['pitch_compliant']}/{s[seeing]['pitch_total']} pitches pass the guard."),
             ("Fastest flow", fastest, f"{s[fastest]['avg_example_s']:.1f} s per example; accuracy "
              f"{s[fastest]['intent_accuracy_pct']:.0f}%.")]
    for i, (head, key, body) in enumerate(picks):
        card(slide, 0.6 + i * 4.1, 1.8, 3.9, 2.2, head, [ok[key]["name"], body], SAND if i == 0 else TINT, size=15)
    base = ok["rules"]["summary"] if "rules" in ok else None
    notes = ["Keep a vision-language model as the default: only it can ground copy in the property images.",
             "Reply understanding is the weakest link for every option, so the code consent gate stays whatever "
             "model is chosen.",
             f"Differences of a few points are one or two of the {len(ok[accurate]['intents'])} cases: treat the "
             "leaders as tied, and re-run on real guest messages and photographs."]
    if base:
        notes.insert(1, f"Without any model the flow still completes ({base['examples_passed']}/6 examples), with "
                     f"template copy and {base['intent_accuracy_pct']:.0f}% reply accuracy: a usable fallback.")
    for i, line in enumerate(notes):
        rect(slide, 0.6, 4.4 + i * 0.63, 0.34, 0.34, TEAL, shape=MSO_SHAPE.OVAL)
        text(slide, 1.15, 4.43 + i * 0.63, 11.5, 0.5, line, 15)


# ------------------------------------------------------------------ close
def closing():
    divider("5. Limits and next steps", "What this does not prove, and what to do next")
    slide = new_slide("Limits of the evidence", "Read before quoting any number")
    for i, (head, body) in enumerate((
            ("Synthetic data", "Propensity and elasticity were generated by rules; AUC of about 0.71-0.73 describes "
             "that data only."), ("Staged price", "$140 follows from an assumed 20% response threshold and chosen list "
             "prices."), ("Scripted replies", "Conversion and revenue reflect the script."),
            ("Small test sets", "A few dozen cases per model, one run each."),
            ("Mock systems", "PMS, POS and messaging are simulated; state is in memory."),
            ("No authentication", "Local demo only; do not expose it to a network."))):
        card(slide, 0.6 + (i % 3) * 4.1, 1.75 + (i // 3) * 2.45, 3.9, 2.2, head, body, size=15)
    slide = new_slide("Next steps", "From demonstration to pilot")
    table(slide, 0.6, 1.75, 12.1, [["Step", "Work", "Exit criterion"],
                                   ["1. Real data", "Connect PMS and POS history; retrain and recalibrate",
                                    "Lift over base rate on real hold-out"],
                                   ["2. Consent and channels", "Opt-in records, SMS/WhatsApp provider, signature checks",
                                    "Legal sign-off"],
                                   ["3. Hardening", "Authentication, persistent state, monitoring",
                                    "Security review passed"],
                                   ["4. Pilot", "One property, controlled test against current messaging",
                                    "Revenue per arrival and opt-out rate"]],
          [2.6, 5.8, 3.7], 15, 0.6, True)


# ------------------------------------------------------------------ appendix
def appendix():
    divider("Appendix", "Stage traces, test cases, API, how to run, glossary and abbreviations")
    for e in flows["examples"]:
        slide = new_slide(f"A. Trace {e['id']}: {e['title']}", f"{e['guest']} ({e['reservation_id']}) · "
                          f"{e['outcome']} · {secs(e['metrics']['total_ms'])}")
        table(slide, 0.6, 1.6, 12.1, [["Stage", "Result", "ms", "MCP", "Model", "Tokens", "Guardrail events"]] + [
            [s["stage"], s["result"], ms(s['latency_ms']), s["mcp_calls"], s["llm_calls"], s["tokens"],
             ", ".join(sorted(set(s["guardrail_events"]))) or "-"] for s in e["stages"]],
            [2.4, 4.3, 0.8, 0.6, 0.7, 0.8, 2.5], 11, 0.4, True)
        lines = [f"{'Guest' if m['role'] == 'guest' else 'Concierge'} ({m['local_time']}): {m['text']}"
                 for m in e["messages"]] or ["No message was sent."]
        top = 1.6 + 0.4 * (len(e["stages"]) + 1) + 0.25
        text(slide, 0.6, top, 12.1, 7.0 - top, lines, 12, INK, space=3)

    keys = list(ok)
    cases = ok[keys[0]]["intents"]
    for part in range(2):
        chunk = range(part * 12, min(len(cases), (part + 1) * 12))
        slide = new_slide(f"A. Reply intent test cases ({part + 1} of 2)",
                          "A = accept, C = counter-offer, D = decline, I = inquiry · * differs from the label")
        short = {"ACCEPT": "A", "COUNTER_OFFER": "C", "DECLINE": "D", "INQUIRY": "I", None: "-"}
        rows = [["Guest message", "Label"] + [ok[k]["name"].split(" (")[0] for k in keys]]
        for i in chunk:
            row = [cases[i]["message"], short[cases[i]["label"]]]
            for k in keys:
                got = ok[k]["intents"][i]["model"]
                row.append(short[got] + ("" if got == cases[i]["label"] else " *"))
            rows.append(row)
        rest = (12.1 - 4.1) / len(keys)
        table(slide, 0.6, 1.6, 12.1, rows, [3.5, 0.6] + [rest] * len(keys), 10, 0.38)

    story("A. REST API", "Swagger UI at /apidocs", "01_flask_swagger", (0, 0, 1440, 1045), "api_swagger",
          "Health, reservations, trigger, reply, flows, audit and output endpoints.",
          "The UI uses only these endpoints.", "Integrators can try calls from the browser.")

    slide = new_slide("A. How to run", "Windows, PowerShell")
    rect(slide, 0.6, 1.7, 12.1, 3.4, NAVY)
    text(slide, 0.85, 1.9, 11.6, 3.1, [
        "python -m venv D:\\venvs\\arc ; D:\\venvs\\arc\\Scripts\\Activate.ps1",
        "pip install -r requirements.txt ; playwright install chromium",
        ".\\run_all.ps1                                  # data, training, servers, screenshots",
        "pytest tests/test_guardrails.py                # no model needed",
        "python presentation/benchmark_models.py ml     # propensity comparison",
        "python presentation/benchmark_models.py llm    # language-model comparison (LM Studio)",
        "python presentation/build_deck.py              # this deck"], 15, WHITE, font="Courier New", space=10)
    text(slide, 0.6, 5.4, 12, 1.2, ["Folders: agents/, mcp_servers/, ml/, api/, ui/, config/, data/, assets/, tests/, "
         "outputs/, presentation/.", "High-level written walkthrough: presentation/END_TO_END_FLOW.md."], 15)
    glossary()


ABBREVIATIONS = [
    ("ADR", "Average Daily Rate", "Average room revenue per sold room per night"),
    ("API", "Application Programming Interface", "How programs call each other"),
    ("AUC", "Area Under the (ROC) Curve", "Ranking quality: 0.5 guessing, 1.0 perfect"),
    ("BAR", "Best Available Rate", "Flexible public room rate with no inclusions"),
    ("BB_INCL", "Bed & Breakfast Included", "Rate code that already includes breakfast"),
    ("CPU / GPU", "Central / Graphics Processing Unit", "General processor / parallel processor"),
    ("CUDA", "Compute Unified Device Architecture", "NVIDIA's GPU computing platform"),
    ("EXEC_CLUB", "Executive Club rate", "Includes breakfast and late checkout here"),
    ("F&B", "Food and Beverage", "Dining and drinks operations"),
    ("JSON", "JavaScript Object Notation", "Structured text format for data exchange"),
    ("LLM", "Large Language Model", "Model that reads and writes text"),
    ("MCP", "Model Context Protocol", "Standard way to expose tools to AI agents"),
    ("ML", "Machine Learning", "Models learned from data"),
    ("PMS", "Property Management System", "Reservations, rooms and guest folios"),
    ("POS", "Point of Sale", "Spa, dining and cabana sales and slots"),
    ("REST", "Representational State Transfer", "Common web API style"),
    ("ROC", "Receiver Operating Characteristic", "True versus false positive trade-off curve"),
    ("SMS", "Short Message Service", "Phone text message"),
    ("T-24h / T-48h", "24 / 48 hours before arrival", "Pre-arrival trigger points"),
    ("VIP", "Very Important Person", "High-value guest, often a walk-in or loyalty member"),
    ("VLM", "Vision-Language Model", "Model that understands images and text"),
    ("YAML", "YAML Ain't Markup Language", "Readable configuration file format"),
]

DOMAIN = [
    ("Ancillary revenue", "Income beyond the room itself: spa, dining, upgrades, cabanas, late checkout."),
    ("Upsell / upgrade", "Selling a higher category or an addition to an existing booking."),
    ("Folio", "The guest's running bill for the stay; charges are posted to it."),
    ("Rate code", "Label on a booking that sets price rules and what is included."),
    ("Loyalty tier", "Membership level (Silver, Gold, Platinum, Diamond) that grants free perks."),
    ("Occupancy", "Share of rooms sold on a date."),
    ("Walk-in", "A guest who books on the spot; capacity is held back for them."),
    ("Inventory buffer", "Share of capacity never sold by automation (10% here)."),
    ("Quiet hours", "Night window in which no proactive message is sent (21:00-08:00)."),
    ("Fatigue cap", "Limit on proactive messages per stay (2)."),
    ("Margin floor", "Lowest price that keeps the required gross margin (40%)."),
    ("Perk deduplication", "Removing items the guest already receives free before pricing."),
]

TECHNICAL = [
    ("Agent", "A step that gathers information and makes one kind of decision using tools."),
    ("LangGraph", "Library that runs agents as a state machine with saved checkpoints."),
    ("Interrupt / checkpoint", "The graph pauses, saves its state and resumes when the guest replies."),
    ("MCP server / tool", "A service exposing named functions an agent can call."),
    ("Policy gateway", "Single point that logs tool calls and decides if a message may be sent."),
    ("Propensity", "Predicted probability that a guest accepts an offer."),
    ("Price elasticity", "How strongly acceptance changes when price changes."),
    ("XGBoost", "Gradient-boosted decision trees, strong on tabular data."),
    ("Expected margin", "Probability of acceptance × (price - cost)."),
    ("Quantisation (Q4 / Q8)", "Storing model weights in fewer bits to fit smaller GPUs."),
    ("Token / latency", "Unit of text a model processes / time taken to respond."),
    ("Fallback", "Rule-and-template behaviour used when no model is reachable."),
]


def glossary():
    for i, chunk in enumerate((ABBREVIATIONS[:11], ABBREVIATIONS[11:])):
        slide = new_slide(f"Abbreviations ({i + 1} of 2)")
        table(slide, 0.6, 1.35, 12.1, [["Short", "Stands for", "Meaning"]] + [list(r) for r in chunk],
              [2.0, 4.1, 6.0], 14, 0.45, True)
    for title, entries in (("Glossary: hospitality terms", DOMAIN), ("Glossary: AI and system terms", TECHNICAL)):
        slide = new_slide(title)
        table(slide, 0.6, 1.35, 12.1, [["Term", "High-level definition"]] + [list(r) for r in entries],
              [3.0, 9.1], 14, 0.43, True)


def fill_contents(toc_slides) -> None:
    groups: list[tuple[str, list]] = []
    for name, title, slide in contents:
        if not groups or groups[-1][0] != name:
            groups.append((name, []))
        groups[-1][1].append((title, slide))
    lines = []  # (label, slide or None for a section heading)
    for name, entries in groups:
        lines.append((name, None))
        lines += [(t, s) for t, s in entries]
    per_column = (len(lines) + 3) // 4
    for column in range(4):
        page, side = divmod(column, 2)
        x, y = 0.6 + side * 6.15, 1.25
        for label, target in lines[column * per_column:(column + 1) * per_column]:
            if target is None:
                text(toc_slides[page], x, y + 0.03, 5.8, 0.26, label, 14, TEAL, True, font=HEAD)
            else:
                number = list(prs.slides).index(target) + 1
                box = text(toc_slides[page], x + 0.15, y + 0.03, 5.1, 0.24,
                           label if len(label) <= 58 else label[:55] + "...", 12)
                box.click_action.target_slide = target
                text(toc_slides[page], x + 5.35, y + 0.03, 0.45, 0.24, str(number), 12, MUTED, align=PP_ALIGN.RIGHT)
            y += 0.27


if __name__ == "__main__":
    toc = opening()
    solution()
    scenarios()
    metrics()
    models()
    closing()
    appendix()
    fill_contents(toc)
    prs.save(OUT)
    print(OUT, len(prs.slides), "slides")
