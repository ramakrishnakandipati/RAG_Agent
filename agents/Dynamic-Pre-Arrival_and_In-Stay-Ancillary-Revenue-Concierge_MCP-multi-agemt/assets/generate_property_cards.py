"""Draw illustrative property cards (PIL) for Qwen3-VL to inspect. These are artwork, not photographs."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import config  # noqa: E402

W, H, SCENE_H = 1200, 900, 640


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _gradient(draw: ImageDraw.ImageDraw, top: tuple, bottom: tuple, y0: int, y1: int) -> None:
    for y in range(y0, y1):
        t = (y - y0) / max(1, y1 - y0 - 1)
        draw.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))


def _suite(d: ImageDraw.ImageDraw) -> None:
    _gradient(d, (120, 190, 235), (225, 240, 250), 0, 300)
    d.ellipse([900, 60, 1010, 170], fill=(255, 214, 90))
    _gradient(d, (20, 120, 160), (60, 170, 190), 300, 450)          # ocean
    d.rectangle([0, 450, W, SCENE_H], fill=(196, 160, 120))         # balcony deck
    for x in range(0, W, 90):
        d.line([(x, 390), (x, 450)], fill=(245, 245, 245), width=8)
    d.line([(0, 390), (W, 390)], fill=(245, 245, 245), width=12)    # railing
    d.rounded_rectangle([90, 490, 520, 610], 50, fill=(70, 200, 215), outline=(255, 255, 255), width=10)
    d.rounded_rectangle([700, 480, 1100, 590], 20, fill=(250, 250, 245))   # daybed
    d.rounded_rectangle([720, 460, 860, 505], 15, fill=(230, 120, 90))


def _spa(d: ImageDraw.ImageDraw) -> None:
    _gradient(d, (92, 64, 52), (160, 118, 92), 0, SCENE_H)
    for x in (260, 940):
        d.ellipse([x - 90, 80, x + 90, 260], fill=(255, 200, 120))
    for y in (300, 430):                                            # two treatment beds
        d.rounded_rectangle([180, y, 620, y + 80], 30, fill=(245, 238, 228))
        d.ellipse([200, y - 30, 280, y + 30], fill=(228, 210, 190))
    d.rounded_rectangle([720, 380, 1120, 590], 90, fill=(64, 168, 170), outline=(236, 226, 210), width=14)
    for x in (110, 660, 1150):
        d.rectangle([x - 10, 540, x + 10, 600], fill=(250, 240, 215))
        d.ellipse([x - 9, 505, x + 9, 540], fill=(255, 170, 60))


def _cabana(d: ImageDraw.ImageDraw) -> None:
    _gradient(d, (90, 170, 240), (210, 235, 252), 0, 330)
    d.ellipse([90, 60, 220, 190], fill=(255, 220, 70))
    _gradient(d, (70, 195, 215), (30, 140, 190), 470, SCENE_H)      # pool
    d.rectangle([0, 330, W, 470], fill=(224, 204, 170))
    d.polygon([(380, 220), (600, 90), (820, 220)], fill=(250, 250, 248))
    for x in (390, 805):
        d.rectangle([x, 215, x + 14, 460], fill=(120, 90, 60))
    d.polygon([(390, 220), (470, 220), (400, 440)], fill=(245, 245, 240))
    d.rounded_rectangle([470, 370, 740, 450], 20, fill=(40, 110, 170))


def _dining(d: ImageDraw.ImageDraw) -> None:
    _gradient(d, (28, 24, 48), (86, 48, 62), 0, SCENE_H)
    for x in range(80, W, 130):
        d.ellipse([x, 70 + (x % 3) * 18, x + 22, 92 + (x % 3) * 18], fill=(255, 205, 110))
    d.ellipse([150, 330, 1050, 640], fill=(242, 236, 226))
    for x in (390, 790):
        d.ellipse([x - 130, 400, x + 130, 560], fill=(255, 255, 255), outline=(200, 170, 110), width=7)
        d.ellipse([x - 40, 450, x + 40, 510], fill=(176, 72, 52))
        d.polygon([(x + 150, 330), (x + 210, 330), (x + 180, 400)], fill=(150, 30, 60))
        d.line([(x + 180, 400), (x + 180, 470)], fill=(210, 210, 215), width=7)


def _late(d: ImageDraw.ImageDraw) -> None:
    _gradient(d, (250, 205, 150), (252, 232, 205), 0, SCENE_H)
    d.rounded_rectangle([140, 380, 880, 600], 30, fill=(250, 250, 250))
    d.rounded_rectangle([140, 300, 200, 620], 20, fill=(120, 84, 62))
    d.rounded_rectangle([230, 350, 420, 430], 30, fill=(214, 226, 240))
    d.ellipse([890, 80, 1110, 300], fill=(255, 255, 255), outline=(60, 60, 70), width=12)
    d.line([(1000, 190), (1000, 115)], fill=(60, 60, 70), width=12)
    d.line([(1000, 190), (1055, 225)], fill=(60, 60, 70), width=12)   # four o'clock


SCENES = {"ocean_suite_upgrade": _suite, "couples_spa_package": _spa, "pool_cabana": _cabana,
          "chef_tasting_dinner": _dining, "breakfast_buffet": _dining, "late_checkout_4pm": _late}


def make_card(offer_id: str, path: Path) -> None:
    offer = config.RULES["offers"][offer_id]
    image = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    SCENES[offer_id](draw)
    draw.rectangle([0, SCENE_H, W, H], fill=(250, 248, 244))
    draw.text((50, SCENE_H + 28), offer["name"], font=_font(58, True), fill=(24, 42, 64))
    for i, perk in enumerate(offer["perks_text"]):
        draw.text((54, SCENE_H + 112 + i * 46), f"•  {perk}", font=_font(34), fill=(60, 70, 85))
    draw.text((W - 360, H - 46), config.RULES["property"]["name"], font=_font(30, True), fill=(30, 110, 130))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main(force: bool = False) -> None:
    for offer_id, offer in config.RULES["offers"].items():
        path = config.ROOT / offer["image"]
        if force or not path.exists():
            make_card(offer_id, path)
            config.get_logger("assets").info("wrote %s", offer["image"])


if __name__ == "__main__":
    main(force=True)
