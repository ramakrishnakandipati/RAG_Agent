"""Create the SQLite database and the property preview images used by Qwen3-VL.

    python data/seed_generator.py            # create only what is missing
    python data/seed_generator.py --force    # rebuild everything

All guests, stays and offer history are synthetic.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import config  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY, guest_name TEXT NOT NULL, phone TEXT NOT NULL,
    loyalty_tier TEXT NOT NULL, rate_code TEXT NOT NULL, room_type TEXT NOT NULL, room_number TEXT,
    check_in TEXT NOT NULL, check_out TEXT NOT NULL, nights INTEGER NOT NULL, adr REAL NOT NULL,
    party_size INTEGER NOT NULL, location TEXT NOT NULL, status TEXT NOT NULL,
    lead_time_days INTEGER NOT NULL, past_upsells INTEGER NOT NULL DEFAULT 0,
    late_checkout TEXT, sms_opt_out INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_res_room ON reservations(room_number, status);
CREATE TABLE IF NOT EXISTS room_inventory (
    room_number TEXT PRIMARY KEY, room_type TEXT NOT NULL, tier_rank INTEGER NOT NULL,
    nightly_rate REAL NOT NULL, upgrade_cost REAL NOT NULL,
    housekeeping_status TEXT NOT NULL, image_path TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pos_slots (
    slot_id TEXT PRIMARY KEY, category TEXT NOT NULL, name TEXT NOT NULL, slot_date TEXT NOT NULL,
    start_time TEXT NOT NULL, capacity INTEGER NOT NULL, rack_price REAL NOT NULL,
    marginal_cost REAL NOT NULL, indoor INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'open',
    reservation_id TEXT, image_path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_slot ON pos_slots(category, slot_date, status);
CREATE TABLE IF NOT EXISTS offer_history (
    offer_id TEXT PRIMARY KEY, reservation_id TEXT NOT NULL, phase TEXT NOT NULL, category TEXT NOT NULL,
    candidate_ref TEXT NOT NULL, offer_name TEXT NOT NULL, base_price REAL NOT NULL,
    marginal_cost REAL NOT NULL, final_price REAL NOT NULL, discount_pct REAL NOT NULL,
    propensity REAL NOT NULL, expected_margin REAL NOT NULL, pricing_token TEXT, sms_copy TEXT,
    visual_observations TEXT, image_path TEXT, status TEXT NOT NULL, weather_condition TEXT,
    vlm_mode TEXT, source TEXT NOT NULL DEFAULT 'live', created_at TEXT NOT NULL, responded_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_offer_res ON offer_history(reservation_id, phase, status);
CREATE TABLE IF NOT EXISTS folio_ledger (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT, reservation_id TEXT NOT NULL, offer_id TEXT UNIQUE,
    description TEXT NOT NULL, category TEXT NOT NULL, amount REAL NOT NULL,
    marginal_cost REAL NOT NULL DEFAULT 0, posted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_folio_res ON folio_ledger(reservation_id);
CREATE TABLE IF NOT EXISTS execution_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT, reservation_id TEXT NOT NULL, thread_id TEXT NOT NULL,
    offer_id TEXT NOT NULL, phase TEXT NOT NULL, node TEXT NOT NULL, status TEXT NOT NULL,
    output_json TEXT NOT NULL, latency_ms REAL NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_trace_res ON execution_traces(reservation_id, id);
"""

# room type -> (rooms, nightly rate, marginal cost of occupying it per night, room numbers)
ROOMS: dict[str, tuple[int, float, float, list[int]]] = {
    "Standard King": (60, 220, 0, list(range(101, 131)) + list(range(201, 231))),
    "Garden Balcony": (40, 280, 20, list(range(301, 341))),
    "Oceanfront Junior Suite": (28, 390, 35, list(range(401, 429))),
    "Panoramic Corner Suite": (16, 520, 55, list(range(501, 517))),
    "Presidential Villa": (6, 1100, 180, list(range(601, 607))),
}

ROOM_ASSETS: dict[str, str] = {
    "Standard King": "room_standard_king.png",
    "Garden Balcony": "room_garden_balcony.png",
    "Oceanfront Junior Suite": "room_oceanfront_junior.png",
    "Panoramic Corner Suite": "room_panoramic_corner.png",
    "Presidential Villa": "room_presidential_villa.png",
}

# name -> (category, rack price, marginal cost, indoor, capacity, start times, copies per time, asset)
SLOT_CATALOG: dict[str, tuple[str, float, float, int, int, list[str], int, str]] = {
    "Couples Hydrotherapy Spa Massage": ("spa", 340, 110, 1, 2, ["11:00", "14:00", "16:00"], 1, "spa_couples_hydro.png"),
    "Deep Tissue Massage": ("spa", 180, 65, 1, 1, ["10:00", "15:00"], 1, "spa_deep_tissue.png"),
    "Chef's Tasting Dinner": ("dining", 295, 120, 1, 4, ["19:00", "20:30"], 2, "dining_chefs_tasting.png"),
    "Terrace Sunset Dinner": ("dining", 160, 70, 0, 4, ["18:00"], 3, "dining_terrace_sunset.png"),
    "Poolside Private Cabana": ("cabana", 250, 60, 0, 4, ["10:00"], 6, "cabana_poolside.png"),
    "4 PM Late Checkout": ("late_checkout", 85, 15, 1, 6, ["16:00"], 8, "late_checkout.png"),
}

# asset file -> (title, badge, scene)
ASSET_CARDS: dict[str, tuple[str, str, str]] = {
    "room_standard_king.png": ("Standard King", "CITY VIEW", "room_city"),
    "room_garden_balcony.png": ("Garden Balcony", "PRIVATE BALCONY", "room_garden"),
    "room_oceanfront_junior.png": ("Oceanfront Junior Suite", "OCEANFRONT BALCONY", "room_ocean"),
    "room_panoramic_corner.png": ("Panoramic Corner Suite", "270° CORNER VIEW", "room_panorama"),
    "room_presidential_villa.png": ("Presidential Villa", "PRIVATE PLUNGE POOL", "villa"),
    "spa_couples_hydro.png": ("Couples Hydrotherapy Suite", "SIDE-BY-SIDE", "spa_couples"),
    "spa_deep_tissue.png": ("Deep Tissue Massage Room", "60 MIN", "spa_single"),
    "dining_chefs_tasting.png": ("Chef's Tasting Dinner", "7 COURSES", "dining_chef"),
    "dining_terrace_sunset.png": ("Terrace Sunset Dinner", "OPEN AIR", "dining_terrace"),
    "cabana_poolside.png": ("Poolside Private Cabana", "RESERVED DAYBED", "cabana"),
    "late_checkout.png": ("4 PM Late Checkout", "STAY LONGER", "late"),
}

W, H = 960, 640


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _gradient(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], top: tuple, bottom: tuple) -> None:
    x0, y0, x1, y1 = box
    for y in range(y0, y1):
        t = (y - y0) / max(1, y1 - y0)
        d.line([(x0, y), (x1, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))


def _sea(d: ImageDraw.ImageDraw, horizon: int, bottom: int) -> None:
    _gradient(d, (0, horizon, W, bottom), (0, 150, 175), (0, 105, 140))
    for row in range(horizon + 14, bottom, 24):
        for x in range((row * 7) % 60, W, 90):
            d.arc([x, row, x + 40, row + 12], 200, 340, fill=(190, 240, 245), width=2)


def _sun(d: ImageDraw.ImageDraw, x: int, y: int, r: int = 42) -> None:
    d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 214, 90))


def _palm(d: ImageDraw.ImageDraw, x: int, base: int) -> None:
    d.line([(x, base), (x + 14, base - 150)], fill=(121, 85, 52), width=14)
    for angle in (-170, -130, -90, -50, -10):
        ex = x + 14 + int(85 * math.cos(math.radians(angle)))
        ey = base - 150 + int(55 * math.sin(math.radians(angle)))
        d.line([(x + 14, base - 150), (ex, ey)], fill=(46, 125, 70), width=12)


def _railing(d: ImageDraw.ImageDraw, top: int, bottom: int) -> None:
    d.rectangle([0, top, W, top + 10], fill=(245, 245, 240))
    for x in range(20, W, 46):
        d.rectangle([x, top, x + 7, bottom], fill=(235, 235, 228))


def _bed(d: ImageDraw.ImageDraw, x: int, y: int, spread: tuple) -> None:
    d.rounded_rectangle([x, y - 60, x + 330, y + 20], 14, fill=(120, 90, 66))
    d.rounded_rectangle([x, y, x + 330, y + 110], 18, fill=(250, 248, 242))
    d.rounded_rectangle([x + 18, y - 22, x + 148, y + 22], 12, fill=(255, 255, 255), outline=(215, 210, 200))
    d.rounded_rectangle([x + 180, y - 22, x + 310, y + 22], 12, fill=(255, 255, 255), outline=(215, 210, 200))
    d.rectangle([x, y + 62, x + 330, y + 110], fill=spread)


def _lounger(d: ImageDraw.ImageDraw, x: int, y: int) -> None:
    d.polygon([(x, y), (x + 120, y), (x + 170, y - 50), (x + 182, y - 40), (x + 132, y + 16), (x, y + 16)],
              fill=(250, 240, 215))
    d.line([(x + 15, y + 16), (x + 10, y + 42)], fill=(121, 85, 52), width=8)
    d.line([(x + 120, y + 16), (x + 126, y + 42)], fill=(121, 85, 52), width=8)


def _candle(d: ImageDraw.ImageDraw, x: int, y: int) -> None:
    d.rectangle([x - 6, y - 44, x + 6, y], fill=(250, 244, 225))
    d.ellipse([x - 7, y - 66, x + 7, y - 44], fill=(255, 170, 50))


def _table(d: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    d.line([(cx, cy), (cx, cy + 90)], fill=(90, 66, 48), width=16)
    d.ellipse([cx - 190, cy - 55, cx + 190, cy + 45], fill=(252, 250, 244))
    for dx in (-100, 100):
        d.ellipse([cx + dx - 52, cy - 22, cx + dx + 52, cy + 22], fill=(235, 235, 235), outline=(190, 160, 90), width=3)
        d.ellipse([cx + dx - 20, cy - 9, cx + dx + 20, cy + 9], fill=(188, 84, 62))
        gx = cx + dx + (62 if dx < 0 else -62)
        d.ellipse([gx - 12, cy - 70, gx + 12, cy - 38], outline=(150, 190, 215), width=3)
        d.line([(gx, cy - 38), (gx, cy - 8)], fill=(150, 190, 215), width=3)
    _candle(d, cx, cy)


def _massage_table(d: ImageDraw.ImageDraw, x: int, y: int) -> None:
    d.rounded_rectangle([x, y, x + 250, y + 46], 20, fill=(252, 250, 244))
    d.rounded_rectangle([x + 14, y - 18, x + 80, y + 8], 12, fill=(255, 255, 255), outline=(200, 195, 185))
    d.rectangle([x + 100, y, x + 250, y + 46], fill=(150, 190, 180))
    for lx in (x + 30, x + 220):
        d.line([(lx, y + 46), (lx, y + 112)], fill=(101, 76, 55), width=10)


def _draw_scene(d: ImageDraw.ImageDraw, scene: str) -> None:
    if scene in ("room_ocean", "room_panorama", "room_city", "room_garden"):
        _gradient(d, (0, 0, W, 330), (120, 195, 240), (255, 225, 190))
        if scene in ("room_ocean", "room_panorama"):
            _sun(d, 780, 120)
            _sea(d, 220, 380)
        elif scene == "room_garden":
            d.rectangle([0, 230, W, 380], fill=(92, 150, 88))
            for x in range(40, W, 120):
                d.ellipse([x, 190, x + 110, 290], fill=(56, 120, 70))
                d.ellipse([x + 40, 235, x + 58, 253], fill=(235, 110, 130))
        else:
            for i, x in enumerate(range(0, W, 110)):
                top = 140 + (i * 53) % 120
                d.rectangle([x, top, x + 92, 380], fill=(105, 118, 140))
                for wy in range(top + 14, 360, 30):
                    for wx in range(x + 12, x + 80, 24):
                        d.rectangle([wx, wy, wx + 11, wy + 15], fill=(255, 226, 140))
        if scene in ("room_ocean", "room_garden"):
            _railing(d, 300, 400)
        d.rectangle([0, 400, W, H], fill=(196, 164, 126))
        frames = [0, 320, 640, 953] if scene == "room_panorama" else [0, 953]
        for x in frames:
            d.rectangle([x, 0, x + 7, 400], fill=(70, 62, 56))
        _bed(d, 90, 440, (38, 96, 128) if "ocean" in scene or "panorama" in scene else (110, 130, 100))
        if scene == "room_ocean":
            _lounger(d, 560, 500)
            _palm(d, 860, 400)
        elif scene == "room_panorama":
            d.rounded_rectangle([560, 470, 860, 540], 26, fill=(70, 110, 125))
            d.ellipse([650, 530, 770, 575], fill=(150, 115, 80))
    elif scene == "villa":
        _gradient(d, (0, 0, W, 300), (110, 185, 240), (255, 220, 180))
        _sea(d, 210, 320)
        d.rectangle([0, 320, W, H], fill=(214, 190, 150))
        d.rectangle([40, 150, 360, 380], fill=(248, 244, 235))
        d.polygon([(20, 160), (200, 80), (380, 160)], fill=(176, 108, 74))
        for x in (80, 180, 280):
            d.rectangle([x, 220, x + 56, 380], fill=(90, 140, 165))
        d.rounded_rectangle([420, 420, 900, 580], 50, fill=(30, 170, 200), outline=(240, 240, 235), width=12)
        _lounger(d, 120, 480)
        _palm(d, 880, 400)
        _palm(d, 420, 380)
    elif scene in ("spa_couples", "spa_single"):
        _gradient(d, (0, 0, W, H), (92, 72, 66), (160, 128, 105))
        d.rounded_rectangle([320, 80, 640, 300], 150, fill=(130, 180, 190))
        _sea(d, 240, 290)
        d.rectangle([0, 290, W, 300], fill=(120, 95, 80))
        d.rectangle([0, 300, 320, H], fill=(145, 115, 95))
        d.rectangle([640, 300, W, H], fill=(145, 115, 95))
        if scene == "spa_couples":
            _massage_table(d, 90, 390)
            _massage_table(d, 620, 390)
            d.ellipse([330, 450, 630, 590], fill=(60, 180, 190), outline=(235, 225, 205), width=14)
            for x, y in ((390, 500), (470, 535), (550, 495)):
                d.ellipse([x, y, x + 18, y + 12], fill=(235, 120, 140))
        else:
            _massage_table(d, 350, 400)
            for x in (180, 210, 240):
                d.ellipse([x, 470 - (240 - x) // 2, x + 52, 500], fill=(90, 90, 92))
        for x in (50, 300, 660, 910):
            _candle(d, x, 590)
    elif scene == "dining_chef":
        _gradient(d, (0, 0, W, H), (38, 28, 34), (96, 62, 50))
        d.rectangle([70, 90, 890, 270], fill=(60, 46, 42), outline=(190, 160, 90), width=4)
        for x in (180, 480, 780):
            d.ellipse([x - 34, 125, x + 34, 185], fill=(245, 245, 240))  # chef toque
            d.rectangle([x - 26, 175, x + 26, 200], fill=(245, 245, 240))
            d.ellipse([x - 18, 195, x + 18, 235], fill=(222, 180, 150))
            d.line([(x, 0), (x, 60)], fill=(190, 160, 90), width=3)
            d.pieslice([x - 30, 45, x + 30, 105], 180, 360, fill=(255, 200, 100))
        _table(d, 480, 450)
    elif scene == "dining_terrace":
        _gradient(d, (0, 0, W, 330), (255, 130, 80), (255, 205, 130))
        _sun(d, 480, 250, 70)
        _sea(d, 270, 400)
        d.rectangle([0, 400, W, H], fill=(150, 112, 82))
        _railing(d, 360, 430)
        _table(d, 480, 500)
        _palm(d, 90, 560)
    elif scene == "cabana":
        _gradient(d, (0, 0, W, 300), (90, 180, 245), (190, 230, 250))
        _sun(d, 860, 90)
        d.rectangle([0, 300, W, 460], fill=(225, 205, 170))
        d.rectangle([0, 460, W, H], fill=(35, 175, 205))
        for x in range(30, W, 110):
            d.arc([x, 500 + (x % 3) * 30, x + 60, 520 + (x % 3) * 30], 200, 340, fill=(205, 245, 250), width=3)
        d.polygon([(220, 200), (480, 90), (740, 200)], fill=(250, 248, 240))
        d.rectangle([220, 200, 740, 222], fill=(30, 90, 130))
        for x in (235, 712):
            d.rectangle([x, 222, x + 14, 440], fill=(121, 85, 52))
        d.polygon([(249, 222), (330, 222), (262, 430), (249, 430)], fill=(255, 255, 255))
        d.polygon([(712, 222), (630, 222), (700, 430), (712, 430)], fill=(255, 255, 255))
        d.rounded_rectangle([320, 350, 640, 430], 20, fill=(30, 90, 130))
        for x in (340, 440, 540):
            d.rounded_rectangle([x, 330, x + 80, 375], 12, fill=(245, 190, 80))
        _palm(d, 90, 440)
        _palm(d, 840, 440)
    else:  # late checkout
        _gradient(d, (0, 0, W, 400), (255, 190, 140), (170, 205, 240))
        _sea(d, 250, 380)
        d.rectangle([0, 380, W, H], fill=(196, 164, 126))
        _bed(d, 110, 450, (150, 90, 110))
        d.ellipse([610, 140, 870, 400], fill=(255, 255, 255), outline=(60, 60, 70), width=12)
        d.line([(740, 270), (740 + 78, 270 + 45)], fill=(60, 60, 70), width=12)  # 4 o'clock
        d.line([(740, 270), (740, 175)], fill=(60, 60, 70), width=8)


def make_asset(filename: str) -> Path:
    title, badge, scene = ASSET_CARDS[filename]
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    _draw_scene(d, scene)
    d.rectangle([0, H - 56, W, H], fill=(20, 32, 48))
    d.text((24, H - 46), title, font=_font(30), fill=(255, 255, 255))
    badge_w = int(d.textlength(badge, font=_font(22))) + 36
    d.rounded_rectangle([W - badge_w - 18, 18, W - 18, 62], 20, fill=(212, 160, 60))
    d.text((W - badge_w, 27), badge, font=_font(22), fill=(20, 32, 48))
    path = config.ASSETS_DIR / filename
    img.save(path)
    return path


def asset_rel(filename: str) -> str:
    return f"data/assets/{filename}"


# ---------------------------------------------------------------- rows
FIRST = ["Ava", "Liam", "Noah", "Mia", "Zoe", "Ethan", "Priya", "Arjun", "Sofia", "Mateo", "Chen", "Aisha",
         "Lucas", "Nina", "Omar", "Elena", "Kai", "Maya", "Diego", "Hana"]
LAST = ["Carter", "Nguyen", "Patel", "Garcia", "Kim", "Rossi", "Okafor", "Silva", "Muller", "Haddad",
        "Tanaka", "Brooks", "Iyer", "Lopez", "Novak"]
RATE_CODES = ["DIRECT_FLEX", "ADV_PURCHASE", "OTA_OPAQUE", "CORP"]
DEMO_UPCOMING, DEMO_IN_HOUSE, TOTAL_STAYS = 26, 14, 5000


def _reservation(rng: random.Random, rid: str, tier: str, room_type: str, room: str, check_in: date,
                 nights: int, status: str) -> tuple:
    rate = ROOMS[room_type][1]
    code = rng.choice(RATE_CODES)
    factor = {"DIRECT_FLEX": 1.0, "ADV_PURCHASE": 0.88, "OTA_OPAQUE": 0.8, "CORP": 0.9}[code]
    return (rid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", f"+1305555{rng.randrange(10000):04d}", tier, code,
            room_type, room, check_in.isoformat(), (check_in + timedelta(days=nights)).isoformat(), nights,
            round(rate * factor, 2), rng.choices([1, 2, 3, 4], [18, 56, 14, 12])[0], config.LOCATION, status,
            rng.randrange(1, 120), rng.choices([0, 1, 2, 3], [62, 24, 10, 4])[0], None, 0)


def _seed(db, rng: random.Random, today: date) -> None:
    for room_type, (count, rate, cost, numbers) in ROOMS.items():
        assert count == len(numbers)
        for number in numbers:
            status = rng.choices(["CLEAN", "INSPECTED", "DIRTY"], [62, 22, 16])[0]
            db.execute("INSERT INTO room_inventory VALUES (?,?,?,?,?,?,?)",
                       (str(number), room_type, config.ROOM_TIERS.index(room_type), rate, cost,
                        "DIRTY" if number == 402 else status, asset_rel(ROOM_ASSETS[room_type])))

    rows: list[tuple] = []
    # Current demo guests: each gets a distinct physical room, so stays never overlap.
    free = {rt: [str(n) for n in spec[3] if n != 402] for rt, spec in ROOMS.items()}
    demo_types = ["Standard King", "Standard King", "Garden Balcony", "Oceanfront Junior Suite",
                  "Standard King", "Garden Balcony", "Panoramic Corner Suite"]
    tiers = ["Platinum", "Gold", "Silver", "Member"]
    for i in range(DEMO_UPCOMING + DEMO_IN_HOUSE):
        room_type = demo_types[i % len(demo_types)]
        room = free[room_type].pop(0)
        in_house = i >= DEMO_UPCOMING
        check_in = today - timedelta(days=1) if in_house else today + timedelta(days=2 + (i // 9))
        rows.append(_reservation(rng, f"RES-{10001 + i}", tiers[i % 4], room_type, room, check_in,
                                 rng.choice([2, 3, 4]), "IN_HOUSE" if in_house else "CONFIRMED"))

    # Historical stays spread over two years (about 14 percent average occupancy).
    types = list(ROOMS)
    for i in range(TOTAL_STAYS - len(rows)):
        room_type = rng.choices(types, [60, 40, 28, 16, 6])[0]
        nights = rng.choices([1, 2, 3, 4, 5], [14, 30, 28, 18, 10])[0]
        check_in = today - timedelta(days=rng.randrange(nights + 2, 730))
        rows.append(_reservation(rng, f"RES-{20001 + i}", rng.choices(config.LOYALTY_TIERS, [44, 28, 18, 10])[0],
                                 room_type, str(rng.choice(ROOMS[room_type][3])), check_in, nights, "CHECKED_OUT"))
    db.executemany("INSERT INTO reservations VALUES (" + ",".join("?" * 18) + ")", rows)

    for offset in range(-1, 21):
        day = (today + timedelta(days=offset)).isoformat()
        for name, (category, rack, cost, indoor, capacity, times, copies, asset) in SLOT_CATALOG.items():
            for t_index, start in enumerate(times):
                for copy in range(copies):
                    slot_id = f"SLT-{category[:3].upper()}-{day}-{start.replace(':', '')}-{name.split()[0][:4]}-{t_index}{copy}"
                    db.execute("INSERT INTO pos_slots VALUES (?,?,?,?,?,?,?,?,?,'open',NULL,?)",
                               (slot_id, category, name, day, start, capacity, rack, cost, indoor, asset_rel(asset)))

    _seed_history(db, rng, rows)


def _seed_history(db, rng: random.Random, rows: list[tuple]) -> None:
    """Synthetic past offers so the dashboard has something to chart. Marked source='seed'."""
    past = [r for r in rows if r[13] == "CHECKED_OUT"]
    names = list(SLOT_CATALOG)
    for i, row in enumerate(rng.sample(past, 1400)):
        rid, check_in = row[0], date.fromisoformat(row[7])
        weather = rng.choices(["SUNNY", "RAINY", "CONFERENCE_PEAK"], [62, 26, 12])[0]
        if rng.random() < 0.35 and row[5] != "Presidential Villa":
            target = config.ROOM_TIERS[config.ROOM_TIERS.index(row[5]) + 1]
            category, name = "room", f"Upgrade to {target}"
            base = round((ROOMS[target][1] - ROOMS[row[5]][1]) * 0.55) * row[9]
            cost = (ROOMS[target][2] - ROOMS[row[5]][2]) * row[9]
            ref = target
        else:
            name = rng.choice(names)
            category, base, cost = SLOT_CATALOG[name][:3]
            ref = name
        discount = rng.choice([0.0, 0.05, 0.1, 0.15, 0.2])
        price = max(round(base * (1 - discount)), cost + config.MIN_NET_MARGIN)
        propensity = round(rng.uniform(0.08, 0.55), 3)
        accepted = rng.random() < propensity
        stamp = datetime.combine(check_in - timedelta(days=2), datetime.min.time(), timezone.utc)
        created = (stamp + timedelta(hours=rng.randrange(8, 20))).isoformat()
        offer_id = f"SEED-{i:05d}"
        db.execute(
            "INSERT INTO offer_history (offer_id,reservation_id,phase,category,candidate_ref,offer_name,base_price,"
            "marginal_cost,final_price,discount_pct,propensity,expected_margin,status,weather_condition,vlm_mode,"
            "source,created_at,responded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'seed','seed',?,?)",
            (offer_id, rid, "pre_arrival", category, ref, name, base, cost, price, discount, propensity,
             round(propensity * (price - cost), 2), "ACCEPTED" if accepted else "DECLINED", weather, created, created))
        if accepted:
            db.execute("INSERT INTO folio_ledger (reservation_id,offer_id,description,category,amount,marginal_cost,"
                       "posted_at) VALUES (?,?,?,?,?,?,?)", (rid, offer_id, name, category, price, cost, created))


def init_database(force: bool = False, today: date | None = None) -> bool:
    """Create assets and the database if missing. Returns True when data was seeded."""
    config.ensure_dirs()
    for filename in ASSET_CARDS:
        if force or not (config.ASSETS_DIR / filename).exists():
            make_asset(filename)
    if force:
        for base in (config.DB_PATH, config.CHECKPOINT_DB_PATH):
            for suffix in ("", "-wal", "-shm"):
                Path(str(base) + suffix).unlink(missing_ok=True)
    with config.get_db() as db:
        db.executescript(SCHEMA)
    with config.get_db(write=True) as db:  # lock first so two processes cannot both seed
        if db.execute("SELECT COUNT(*) FROM reservations").fetchone()[0]:
            return False
        _seed(db, random.Random(42), today or date.today())
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="delete and rebuild the database and images")
    args = parser.parse_args()
    seeded = init_database(force=args.force)
    counts = {t: config.query_one(f"SELECT COUNT(*) AS n FROM {t}")["n"]
              for t in ("reservations", "room_inventory", "pos_slots", "offer_history", "folio_ledger")}
    print(("Seeded" if seeded else "Already present") + f": {config.DB_PATH}")
    print(", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"Images: {len(ASSET_CARDS)} in {config.ASSETS_DIR}")
