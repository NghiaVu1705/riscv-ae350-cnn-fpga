"""Sinh ảnh biển số đồ chơi mẫu để kiểm thử tool khi chưa có ảnh chụp."""
from __future__ import annotations
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LETTERS = "ABCDEFGHKLMNPRSTUVXYZ"   # 21 chữ cái theo CharNet (bỏ I J O Q W)
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default(size=size)


def random_plate() -> str:
    return f"{random.randint(10, 99)}{random.choice(LETTERS)}{random.randint(0, 99999):05d}"[:8]


def make_sample(out: Path, idx: int) -> None:
    rng = random.Random()
    W, H = 1280, 720
    bg = (rng.randint(30, 90), rng.randint(40, 110), rng.randint(20, 80))
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    # nền nhấp nhô giả góc chụp
    for _ in range(40):
        x, y = rng.randint(0, W), rng.randint(0, H)
        r = rng.randint(20, 160)
        c = tuple(min(255, max(0, v + rng.randint(-28, 28))) for v in bg)
        d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    # thân xe đồ chơi (hộp + bánh) — đặt gần tâm để dễ demo
    cx, cy = W // 2 + rng.randint(-90, 90), H // 2 + rng.randint(-60, 60)
    body = tuple(rng.randint(90, 220) for _ in range(3))
    d.rounded_rectangle((cx - 300, cy - 170, cx + 300, cy + 130), 40, fill=body,
                        outline=(20, 20, 20), width=6)
    d.ellipse((cx - 260, cy + 70, cx - 140, cy + 190), fill=(25, 25, 25))
    d.ellipse((cx + 140, cy + 70, cx + 260, cy + 190), fill=(25, 25, 25))
    # biển số nền trắng
    text = random_plate()
    f = _font(64)
    tw = d.textbbox((0, 0), text, font=f)
    w5, h5 = tw[2] - tw[0], tw[3] - tw[1]
    pw, ph = w5 + 60, h5 + 44
    px, py = cx - pw // 2 + rng.randint(-60, 60), cy - 100 + rng.randint(-30, 30)
    d.rounded_rectangle((px, py, px + pw, py + ph), 10, fill=(250, 250, 245),
                        outline=(10, 10, 10), width=4)
    d.text((px + 30 - tw[0], py + 22 - tw[1]), text, font=f, fill=(15, 15, 15))
    img.save(out, "JPEG", quality=92)


def make_samples(raw_dir: Path, n: int = 4) -> list[str]:
    names = []
    for i in range(1, n + 1):
        name = f"SAMPLE_{i:02d}.jpg"
        make_sample(raw_dir / name, i)
        names.append(name)
    return names
